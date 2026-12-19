"""Sondagem do HidroWebService (ANA) - chamada de teste.

Uso (PowerShell):
    $env:HIDROWEB_ID  = "seu_identificador"
    $env:HIDROWEB_PWD = "sua_senha"
    python examples/hidroweb_probe.py 65310000 --year 2020

O script:
  1. baixa a especificação OpenAPI (não exige login) e lista os
     parâmetros reais das rotas HidroSerie*;
  2. autentica uma vez e pega o token (o token NÃO é salvo nem impresso);
  3. consulta o inventário da estação e a série convencional de vazão
     de um ano;
  4. salva as respostas JSON brutas em tests/fixtures/hidroweb/.

Só usa a biblioteca padrão. Nenhuma credencial é gravada em disco.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.ana.gov.br/hidrowebservice"
SPEC_PATHS = ["/v3/api-docs", "/v2/api-docs"]
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "hidroweb"
TIMEOUT = 120


def http_get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8"))


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"  salvo: {path}")


def get_spec():
    for p in SPEC_PATHS:
        try:
            spec = http_get(BASE + p)
            print(f"[1] OpenAPI obtido em {p}")
            return spec
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            print(f"    {p}: {e}")
    return None


def route_params(spec, key):
    """Return (path, [param dicts]) of the GET route whose path has key."""
    for path, ops in (spec or {}).get("paths", {}).items():
        if key.lower() in path.lower() and "get" in ops:
            return path, ops["get"].get("parameters", [])
    return None, []


def build_query(params, station, start, end):
    """Fill the route's parameters by keyword, keeping the exact names."""
    q = {}
    for p in params:
        if p.get("in") != "query":
            continue
        n = p["name"]
        low = n.lower()
        if "estac" in low or "codigo" in low or "código" in low:
            q[n] = station
        elif "filtro" in low:
            q[n] = "DATA_LEITURA"
        elif "inicial" in low and "data" in low:
            q[n] = start
        elif "final" in low and "data" in low:
            q[n] = end
        elif p.get("required"):
            print(f"    aviso: parâmetro obrigatório não mapeado: {n!r}")
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("station", help="código da estação, ex. 65310000")
    ap.add_argument("--year", type=int, default=2020)
    a = ap.parse_args()

    user = os.environ.get("HIDROWEB_ID")
    pwd = os.environ.get("HIDROWEB_PWD")
    if not user or not pwd:
        sys.exit("Defina HIDROWEB_ID e HIDROWEB_PWD no ambiente.")

    # 1. Especificação e parâmetros reais
    spec = get_spec()
    if spec:
        save("openapi.json", spec)
        print("    rotas HidroSerie* e parâmetros:")
        for path, ops in spec.get("paths", {}).items():
            if "HidroSerie" in path or "Inventario" in path:
                names = [p["name"] for p in ops.get("get", {})
                         .get("parameters", [])]
                print(f"      {path}: {names}")

    # 2. Token (uma única autenticação)
    auth = http_get(BASE + "/EstacoesTelemetricas/OAUth/v1",
                    {"Identificador": user, "Senha": pwd})
    token = (auth.get("items") or {}).get("tokenautenticacao") \
        if isinstance(auth.get("items"), dict) else None
    token = token or auth.get("tokenautenticacao")
    if not token:
        keys = list(auth.keys())
        sys.exit(f"Token não encontrado na resposta. Chaves: {keys}")
    print(f"[2] token obtido ({len(token)} caracteres)")
    hdr = {"Authorization": f"Bearer {token}"}

    start, end = f"{a.year}-01-01", f"{a.year}-12-31"
    jobs = [("HidroInventarioEstacoes", f"inventario_{a.station}.json"),
            ("HidroSerieVazao", f"vazao_{a.station}_{a.year}.json")]

    # 3. Consultas
    for key, fname in jobs:
        path, params = route_params(spec, key)
        path = path or f"/EstacoesTelemetricas/{key}/v1"
        q = build_query(params, a.station, start, end) if params else {
            "Código da Estação": a.station, "Tipo Filtro Data": "DATA_LEITURA",
            "Data Inicial (yyyy-MM-dd)": start,
            "Data Final (yyyy-MM-dd)": end}
        if key == "HidroInventarioEstacoes":
            q = {k: v for k, v in q.items()
                 if "estac" in k.lower() or "código" in k.lower()
                 or "codigo" in k.lower()}
        url = BASE + path + "?" + urllib.parse.urlencode(q)
        print(f"[3] {key}: {path} {list(q)}")
        try:
            data = http_get(url, hdr)
        except urllib.error.HTTPError as e:
            print(f"    HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}")
            continue
        save(fname, data)
        items = data.get("items") or []
        print(f"    status={data.get('status')} itens={len(items)}")
        if items:
            print(f"    campos: {sorted(items[0].keys())}")


if __name__ == "__main__":
    main()
