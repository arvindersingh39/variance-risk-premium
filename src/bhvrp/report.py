"""Computed reports, with authoritative-source-gated replication comparisons."""
from __future__ import annotations
import pandas as pd


def render_report(tables: dict[str, pd.DataFrame], sample: tuple[str, str],
                  out_path: str) -> None:
    from pathlib import Path
    from .io import read_json
    exact = sample == ('1990-01-02', '2010-10-01')
    published = None
    if exact:
        path = Path(__file__).with_name('published.json')
        if not path.exists():
            raise RuntimeError('missing authoritative proposal Appendix B resource bhvrp/published.json')
        published = read_json(str(path))
    def text(x):
        if x is None or pd.isna(x):
            return ''
        return str(x).replace('|', '\\|').replace('\n', ' ')
    lines = ['# Variance premium study', '',
             'Mode: ' + ('published comparison' if exact else 'computed only'),
             f'Sample: {sample[0]} to {sample[1]}', '',
             'Units: returns in percent; CV and VP in monthly percent squared; VIX in annualized percent.', '']
    for title, table in tables.items():
        lines += [f'## {text(title)}', '']
        headers = ['Row']
        for c in table.columns:
            headers.append(text(c) + (' computed' if exact else ''))
            if exact:
                headers.append(text(c) + ' published')
        lines += ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |']
        source = None
        if exact:
            source = published.get(title)
            if not source or not source.get('source_note'):
                raise RuntimeError(f'Appendix B missing table/source note: {title}')
        for row, values in table.iterrows():
            cells = [text(row)]
            for c, value in values.items():
                cells.append(text(value))
                if exact:
                    data = source.get('values', source)
                    if str(row) not in data or str(c) not in data[str(row)]:
                        raise RuntimeError(f'Appendix B missing label: {title}/{row}/{c}')
                    p = data[str(row)][str(c)]
                    cells.append('unavailable' if p is None else text(p))
            lines.append('| ' + ' | '.join(cells) + ' |')
        if exact:
            lines.append('Source: ' + source['source_note'])
        lines.append('')
    root = Path(out_path).parent
    root.mkdir(parents=True, exist_ok=True)
    for name in ('realtime_diagnostics.json', 'metadata.json'):
        if (root/name).exists():
            import json
            lines += ['## ' + name, '', '```json', json.dumps(read_json(str(root/name)), indent=2), '```', '']
    lines += ['## Artifacts', ''] + [f'- [{p.name}]({p.name})' for p in sorted(root.iterdir()) if p.is_file() and p.name != Path(out_path).name]
    root.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
