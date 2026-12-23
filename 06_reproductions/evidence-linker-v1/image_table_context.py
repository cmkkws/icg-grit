"""Bind saved table transcriptions to the JATS wrappers from the same source."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

_JATS_STRUCTURE = str(Path(__file__).resolve().parents[1] / "jats-structure")
if _JATS_STRUCTURE not in sys.path:
    sys.path.insert(0, _JATS_STRUCTURE)

from enrich_image_tables import XLINK, restore_table, write_json


def read_image_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_bytes())
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("documents"), dict):
        raise ValueError("Expected a version 1 image OCR manifest")
    return manifest["documents"]


def extract_figure_graphics(fig_block):
    graphics = list(fig_block.get('graphics') or ())

    def visit(block):
        for child in block.get('blocks') or ():
            if child.get('kind') == 'graphic':
                graphics.append(child)
            elif child.get('kind') not in {'fig', 'table-wrap', 'table'}:
                visit(child)

    visit(fig_block)
    return graphics


def sort_ocr_lines(lines):
    positioned, unpositioned = [], []
    for index, line in enumerate(lines):
        if not isinstance(line, dict):
            raise ValueError('Invalid OCR line')
        text = str(line.get('text') or '').strip()
        if not text:
            continue
        try:
            polygon = line['polygon']
            if not isinstance(polygon, list) or len(polygon) < 2:
                raise ValueError('Invalid polygon')
            xs = [float(p[0]) for p in polygon]
            ys = [float(p[1]) for p in polygon]
            if not all(__import__('math').isfinite(v) for v in xs + ys):
                raise ValueError('Invalid polygon')
            positioned.append((min(ys), max(ys), min(xs), index, line, text))
        except (KeyError, TypeError, ValueError, IndexError):
            unpositioned.append((index, line, text))
    positioned.sort(key=lambda p: (p[0], p[2], p[3]))
    bands = []
    for entry in positioned:
        if not bands or entry[0] > max(p[1] for p in bands[-1]):
            bands.append([entry])
        else:
            bands[-1].append(entry)
    ordered = [(p[4], p[5]) for band in bands for p in sorted(band, key=lambda p: (p[2], p[3]))]
    ordered.extend((line, text) for _, line, text in unpositioned)
    return ordered


def restore_image_figures(document, inventory, predictions: Path, *, xml_sha256: str):
    if inventory is None:
        return []
    if inventory['xml_sha256'] != xml_sha256:
        raise ValueError(f"OCR manifest XML checksum differs for {document['pmid']}")
    figures, audits = [], []

    def collect(block):
        if block.get('kind') == 'fig':
            figures.append(block)
        for child in block.get('blocks') or ():
            collect(child)

    for region in document['regions']:
        collect(region)
    for asset in inventory['assets']:
        if asset.get('kind') != 'figure':
            continue
        digest, href = asset.get('image_sha256'), asset.get('href')
        audit = {'xml_id': asset.get('xml_id'), 'href': href, 'image_sha256': digest}
        audits.append(audit)
        targets = [fig for fig in figures if (not asset.get('xml_id') or fig.get('xml_id') == asset['xml_id'])
                   and any(g.get('attributes', {}).get(XLINK) == href for g in extract_figure_graphics(fig))]
        if len(targets) != 1:
            audit['status'] = 'unmatched_wrapper'
            continue
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            audit['status'] = 'missing_image'
            continue
        path = predictions / f'{digest}.json'
        if not path.is_file():
            audit['status'] = 'missing_prediction'
            continue
        try:
            payload = path.read_bytes()
            prediction = json.loads(payload)
            if prediction.get('image_sha256') != digest or not isinstance(prediction.get('lines'), list):
                raise ValueError('Missing hash-bound OCR lines')
            ordered = sort_ocr_lines(prediction['lines'])
            if not ordered:
                audit['status'] = 'ocr_empty'
                continue
            prediction_hash = sha256(payload).hexdigest()
            lines = [{'id': str(line.get('id', i)), 'text': ' '.join(text.split()),
                      'confidence': float(line.get('confidence', 0.0)), 'image_sha256': digest,
                      'prediction_sha256': prediction_hash, 'href': href}
                     for i, (line, text) in enumerate(ordered)]
            asset_source = {'engine': prediction.get('engine') or 'PaddleOCR',
                            'revision': prediction.get('revision'), 'image_sha256': digest,
                            'prediction_sha256': prediction_hash, 'href': href, 'lines': lines}
            fig = targets[0]
            assets = fig.setdefault('ocr_assets', [])
            assets.append(asset_source)
            if len(assets) == 1:
                fig['ocr'] = {'type': 'figure_ocr', **asset_source, 'assets': list(assets)}
            else:
                fig['ocr'] = {'type': 'figure_ocr', 'assets': list(assets),
                              'lines': [{**line, 'id': f"{panel['href']}:{line['id']}"}
                                        for panel in assets for line in panel['lines']]}
            fig['report_figure_ocr_provenance'] = True
            audit['status'] = 'ocr_parsed'
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            audit.update(status='invalid_prediction', error=str(exc))
    return audits


def restore_image_tables(document, inventory, predictions: Path, *, xml_sha256: str, findings=None):
    """Enrich image-only wrappers in a freshly loaded document. Return image-level audit records."""
    if inventory is None:
        return []
    if inventory["xml_sha256"] != xml_sha256:
        raise ValueError(f"OCR manifest XML checksum differs for {document['pmid']}")
    audits = []
    wrappers = []

    def collect(block):
        if block.get("kind") == "table-wrap":
            wrappers.append(block)
        for child in block.get("blocks", ()):
            collect(child)

    for region in document["regions"]:
        collect(region)

    table_assets = [asset for asset in inventory["assets"] if asset["kind"] == "graphic_table"]
    for asset in table_assets:
        xml_id = asset.get("xml_id")
        targets = [
            wrapper for wrapper in wrappers
            if (not xml_id or wrapper.get("xml_id") == xml_id)
            and any(graphic["attributes"].get(XLINK) == asset["href"] for graphic in wrapper.get("graphics", ()))
        ]
        digest = asset.get("image_sha256")
        audit = {"xml_id": xml_id, "href": asset["href"], "image_sha256": digest}
        audits.append(audit)
        if len(targets) != 1:
            audit["status"] = "unmatched_wrapper"
            continue
        wrapper = targets[0]
        if wrapper.get("tables") and wrapper.get("status") != "ocr_parsed":
            audit["status"] = "native_table"
            continue
        if wrapper.get("status") == "ocr_parsed":
            audit["status"] = "alternate"
            continue
        hrefs = {graphic["attributes"].get(XLINK) for graphic in wrapper["graphics"]} - {None, ""}
        if len(hrefs) > 1:
            available = {item["href"]: item.get("image_sha256") for item in table_assets
                         if item.get("xml_id") == xml_id and item["href"] in hrefs}
            if set(available) != hrefs or None in available.values() or len(set(available.values())) != 1:
                audit["status"] = "ambiguous_graphics"
                continue
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or asset.get("asset_key") != digest:
            audit["status"] = "missing_image"
            continue
        prediction_path = predictions / f"{digest}.json"
        if not prediction_path.is_file():
            audit["status"] = "missing_prediction"
            continue
        payload = prediction_path.read_bytes()
        try:
            prediction = json.loads(payload)
            raw = prediction.get("raw")
            if prediction.get("image_sha256") != digest or not isinstance(raw, str) or not raw.strip():
                raise ValueError("Missing hash-bound OTSL output")
            source = {**wrapper, "xml_path": wrapper.get("xml_path") or asset.get("wrapper_xml_path")}
            source["graphics"] = [
                {**graphic, "xml_path": graphic["xml_path"] or asset.get("xml_path")}
                for graphic in wrapper["graphics"] if graphic["attributes"].get(XLINK) == asset["href"]
            ]
            restored = restore_table(
                source, {"graphic": asset["href"], "sha256": digest,
                         "file": asset.get("image_path") or asset["href"],
                         "source": asset.get("url") or asset["href"]},
                raw, sha256(payload).hexdigest(), [*prediction.get("findings", []), *(findings or {}).get(digest, [])],
            )
            restored["ocr"]["revision"] = prediction.get("table_revision") or prediction.get("revision")
            wrapper.update(restored, report_ocr_provenance=True)
            audit["status"] = "ocr_parsed"
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            audit.update(status="invalid_prediction", error=str(exc))
    return audits


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", required=True, type=Path, help="Parsed ICG papers directory.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    papers, output = args.papers.resolve(), args.output_dir.resolve()
    if output.is_relative_to(papers) or papers.is_relative_to(output) or output.exists():
        parser.error("Choose a new output directory outside the parsed corpus")
    files = sorted(papers.glob("PMID*.json"))
    if not files or not args.predictions.is_dir():
        parser.error("Expected parsed papers and an OCR predictions directory")
    inventory = read_image_manifest(args.manifest)
    by_hash = {entry["xml_sha256"]: entry for entry in inventory.values()}
    documents = {}
    audit = {}
    figure_audit = {}
    for path in files:
        document = json.loads(path.read_bytes())
        source_hash = document["source"]["sha256"]
        entry = by_hash.get(source_hash)
        audit[path.stem] = restore_image_tables(document, entry, args.predictions, xml_sha256=source_hash)
        figure_audit[path.stem] = restore_image_figures(document, entry, args.predictions, xml_sha256=source_hash)
        if entry is not None:
            document["image_figures"] = [asset for asset in entry["assets"] if asset["kind"] == "figure"]
        documents[path.name] = document
    destination = output / "papers"
    destination.mkdir(parents=True, exist_ok=False)
    for name, document in documents.items():
        write_json(destination / name, document)
    write_json(output / "image_table_audit.json", audit)
    write_json(output / "image_figure_audit.json", figure_audit)


if __name__ == "__main__":
    main()
