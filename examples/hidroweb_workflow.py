"""Simulação de operação do dia a dia com o HidroWebService (ANA).

Fluxo completo para uma estação fluviométrica convencional:

    1. credenciais  -> variáveis de ambiente (nada no código)
    2. inventário   -> período de dados da estação
    3. download     -> série convencional, um ano por requisição
    4. cache        -> JSON bruto por ano; ano fechado não é baixado de novo
    5. padronização -> mesmo leitor do CSV (ImportCSV._read_wide)
    6. relatório    -> falhas por ano, níveis de consistência, Q50/Q90/Q95,
                       Q7,10 e Qmax,100
    7. figuras      -> hidrograma e curva de permanência

Este script é o protótipo do futuro ``hymodel.anadata.api``: as funções
abaixo viram o módulo depois que os campos reais forem confirmados.

Uso (PowerShell, na raiz do Hymodel):
    $env:HIDROWEB_ID  = "seu_identificador"
    $env:HIDROWEB_PWD = "sua_senha"
    python examples/hidroweb_workflow.py                    # 65310000, vazão
    python examples/hidroweb_workflow.py --start 2000 --end 2010
    python examples/hidroweb_workflow.py --consistency 2   # só consistidos
    python examples/hidroweb_workflow.py --refresh         # ignora o cache

Saídas em data/HIDROWEB/<estacao>/:
    01_RAW/   JSON bruto da API (inventário, OpenAPI, um arquivo por ano)
    02_SERIE/ série diária padronizada (CSV ; e vírgula decimal)
    03_FIG/   hidrograma e curva de permanência
    04_REL/   resumo em texto
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # usa o hymodel da pasta, sem instalar

from hymodel.anadata import ImportCSV  # noqa: E402
from hymodel.anadata.standardize import (  # noqa: E402
    normalize_columns, normalize_name)

BASE = "https://www.ana.gov.br/hidrowebservice"
TIMEOUT = 180
PAUSE = 0.5          # segundos entre requisições (respeito ao serviço)
TOKEN_TTL = 50 * 60  # renova antes dos 60 min informados pela ANA

ROUTES = {"vazao": "HidroSerieVazao",
          "cota": "HidroSerieCotas",
          "chuva": "HidroSerieChuva"}
INV_START = {"vazao": "Data_Periodo_Desc_liquida_Inicio",
             "cota": "Data_Periodo_Escala_Inicio",
             "chuva": "Data_Periodo_Pluviometro_Inicio"}


# ----------------------------------------------------------------------
# 1. Cliente (token + requisições)

class Client:
    """Mínimo de cliente HTTP: um token reaproveitado, retry e pausa."""

    def __init__(self, user, password, spec_cache: Path):
        self._user, self._pwd = user, password
        self._token, self._t0 = None, 0.0
        self.spec = self._load_spec(spec_cache)
        self.n_requests = 0

    # -- OpenAPI: nomes exatos dos parâmetros de cada rota
    def _load_spec(self, path: Path):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        for p in ("/v3/api-docs", "/v2/api-docs"):
            try:
                spec = self._raw_get(BASE + p)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(spec, ensure_ascii=False),
                                encoding="utf-8")
                return spec
            except (urllib.error.HTTPError, urllib.error.URLError):
                continue
        print("  aviso: OpenAPI indisponível; usando nomes de parâmetros padrão")
        return {}

    def route(self, key):
        """(path, [nomes dos parâmetros de query]) da rota GET com 'key'."""
        for path, ops in self.spec.get("paths", {}).items():
            if key.lower() in path.lower() and "get" in ops:
                names = [p["name"] for p in ops["get"].get("parameters", [])
                         if p.get("in") == "query"]
                return path, names
        return f"/EstacoesTelemetricas/{key}/v1", []

    # -- HTTP
    @staticmethod
    def _raw_get(url, headers=None):
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.loads(r.read().decode("utf-8"))

    def _auth(self):
        if self._token and time.time() - self._t0 < TOKEN_TTL:
            return self._token
        r = self._raw_get(BASE + "/EstacoesTelemetricas/OAUth/v1",
                          {"Identificador": self._user, "Senha": self._pwd})
        items = r.get("items")
        tok = items.get("tokenautenticacao") if isinstance(items, dict) else None
        tok = tok or r.get("tokenautenticacao")
        if not tok:
            raise RuntimeError(f"Token ausente na resposta: {list(r)}")
        self._token, self._t0 = tok, time.time()
        print("  token obtido")
        return tok

    def get(self, path, query, tries=3):
        url = BASE + path + "?" + urllib.parse.urlencode(query)
        for k in range(tries):
            time.sleep(PAUSE)
            self.n_requests += 1
            try:
                return self._raw_get(
                    url, {"Authorization": f"Bearer {self._auth()}"})
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                if e.code == 401 and k == 0:
                    self._token = None          # token vencido: renova 1x
                    continue
                if e.code == 404 or "nenhum" in body.lower():
                    return {"items": []}        # período sem dados
                if e.code >= 500 or e.code == 429:
                    time.sleep(2 ** (k + 1))
                    continue
                raise RuntimeError(f"HTTP {e.code} em {path}: {body}") from e
            except urllib.error.URLError:
                time.sleep(2 ** (k + 1))
        raise RuntimeError(f"Falhou após {tries} tentativas: {path}")


def fill_query(names, station, start=None, end=None):
    """Preenche os parâmetros pelo significado, mantendo os nomes da ANA."""
    if not names:  # sem OpenAPI: nomes do Swagger (a confirmar)
        names = ["Código da Estação", "Tipo Filtro Data",
                 "Data Inicial (yyyy-MM-dd)", "Data Final (yyyy-MM-dd)"]
    q = {}
    for n in names:
        low = normalize_name(n)  # 'Código da Estação' -> 'codigodaestacao'
        if "estac" in low:  # 'Código da Estação' (não 'Código da Bacia')
            q[n] = station
        elif "filtro" in low and start:
            q[n] = "DATA_LEITURA"
        elif "inicial" in low and "data" in low and start:
            q[n] = start
        elif "final" in low and "data" in low and end:
            q[n] = end
    return q


# ----------------------------------------------------------------------
# 2-4. Inventário e download com cache

def inventory(client, station, raw_dir: Path, refresh=False):
    f = raw_dir / "inventario.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text(encoding="utf-8"))
    path, names = client.route("HidroInventarioEstacoes")
    q = fill_query([n for n in names if "estac" in normalize_name(n)]
                   or ["Código da Estação"], station)
    data = client.get(path, q)
    f.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    return data


def fetch_years(client, station, kind, years, raw_dir: Path, refresh=False):
    """Baixa um ano por requisição. Ano fechado em cache não é rebaixado."""
    path, names = client.route(ROUTES[kind])
    this_year = date.today().year
    items, n_cache, n_down = [], 0, 0
    for y in years:
        f = raw_dir / f"{kind}_{y}.json"
        if f.exists() and not refresh and y < this_year:
            data = json.loads(f.read_text(encoding="utf-8"))
            n_cache += 1
        else:
            q = fill_query(names, station, f"{y}-01-01", f"{y}-12-31")
            data = client.get(path, q)
            f.write_text(json.dumps(data, ensure_ascii=False),
                         encoding="utf-8")
            n_down += 1
            print(f"  {y}: {len(data.get('items') or [])} registros")
        items.extend(data.get("items") or [])
    print(f"  anos do cache: {n_cache} | baixados: {n_down} | "
          f"requisições: {client.n_requests}")
    return items


# ----------------------------------------------------------------------
# 5. Padronização (reaproveita o leitor de CSV)

def items_to_daily(items, kind, consistency=None) -> pd.Series:
    """JSON da série convencional -> Series diária, igual ao CSV."""
    if not items:
        raise ValueError("A API não retornou registros no período.")
    df = normalize_columns(pd.DataFrame(items).astype(str))
    day_cols = [c for c in df.columns if re.fullmatch(rf"{kind}\d{{2}}", c)]
    date_cols = [c for c in df.columns if c.startswith("data") and not any(
        x in c for x in ("atualiz", "ultima", "insercao", "alteracao"))]
    if not day_cols or not date_cols:
        raise ValueError(
            "Layout inesperado. Campos recebidos: " + ", ".join(df.columns))
    reader = ImportCSV(kind=kind, dayfirst=False, consistency=consistency,
                       name=kind.capitalize())
    return reader._read_wide(df, date_cols[0], day_cols, Path("HidroWebAPI"))


# ----------------------------------------------------------------------
# 6-7. Relatório e figuras

def br(x, nd=2):
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def report(s: pd.Series, items, kind, station, inv) -> str:
    from hymodel.hydrology import Flow

    L = []
    meta = (inv.get("items") or [{}])[0] if inv else {}
    L.append(f"Estação {station} - {meta.get('Estacao_Nome', '?')} "
             f"({meta.get('Municipio_Nome', '?')}/{meta.get('UF_Estacao', '?')})")
    if meta.get("Area_Drenagem"):
        L.append(f"Área de drenagem: {br(float(meta['Area_Drenagem']), 0)} km²")
    L.append(f"Período: {s.index.min():%d/%m/%Y} a {s.index.max():%d/%m/%Y} "
             f"({len(s)} dias, {br(100 * s.isna().mean(), 1)}% de falhas)")

    lv = pd.DataFrame(items)
    col = next((c for c in lv.columns if "consist" in c.lower()), None)
    if col:
        cnt = lv[col].value_counts().sort_index()
        L.append("Meses por nível de consistência: "
                 + ", ".join(f"{k}: {v}" for k, v in cnt.items()))

    gaps = s.isna().groupby(s.index.year).sum()
    bad = gaps[gaps > 15]
    L.append(f"Anos com mais de 15 dias de falha ({len(bad)}): "
             + (", ".join(f"{y} ({n})" for y, n in bad.items()) or "nenhum"))

    if kind == "vazao":
        fl = Flow(s)
        perm = fl.permanence((50, 90, 95))
        L.append("Permanência: " + ", ".join(
            f"{k} = {br(v)} m³/s" for k, v in perm.items()))
        for fn, lab in ((lambda: fl.min_flow(7, 10, n_boot=200, seed=1), "Q7,10"),
                        (lambda: fl.max_flow(1, 100, n_boot=200, seed=1), "Qmax,100")):
            try:
                r = fn()
                ci = (f" (IC 90%: {br(r.ci[0])} a {br(r.ci[1])})"
                      if r.ci else "")
                L.append(f"{lab} = {br(r.value)} m³/s{ci}, "
                         f"{len(r.annual_extremes)} anos, dist. {r.dist}")
            except Exception as e:  # série curta, anos incompletos etc.
                L.append(f"{lab}: não calculado ({e})")
    return "\n".join(L)


def figures(s: pd.Series, kind, station, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    unit = {"vazao": "Vazão (m³/s)", "cota": "Cota (cm)",
            "chuva": "Chuva (mm)"}[kind]

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(s.index, s.values, lw=0.6, color="#1f5a8a")
    ax.set_ylabel(unit)
    ax.set_title(f"{station} - série diária")
    ax.yaxis.set_major_formatter(comma)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{kind}_hidrograma.png", dpi=150)
    plt.close(fig)

    if kind == "vazao":
        q = s.dropna().sort_values(ascending=False).to_numpy()
        p = (pd.RangeIndex(1, len(q) + 1) / (len(q) + 1) * 100).to_numpy()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.semilogy(p, q, color="#1f5a8a")
        ax.set_xlabel("Permanência (%)")
        ax.set_ylabel(unit)
        ax.set_title(f"{station} - curva de permanência")
        ax.yaxis.set_major_formatter(comma)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(fig_dir / "vazao_permanencia.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("station", nargs="?", default="65310000")
    ap.add_argument("--kind", default="vazao", choices=list(ROUTES))
    ap.add_argument("--start", type=int, help="ano inicial (padrão: inventário)")
    ap.add_argument("--end", type=int, default=date.today().year)
    ap.add_argument("--consistency", type=int, choices=(1, 2),
                    help="1 = bruto, 2 = consistido; padrão: melhor por dia")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "HIDROWEB")
    a = ap.parse_args(argv)

    user, pwd = os.environ.get("HIDROWEB_ID"), os.environ.get("HIDROWEB_PWD")
    if not user or not pwd:
        sys.exit("Defina HIDROWEB_ID e HIDROWEB_PWD no ambiente.")

    base = a.out / a.station
    raw, ser, fig, rel = (base / d for d in
                          ("01_RAW", "02_SERIE", "03_FIG", "04_REL"))
    for d in (raw, ser, fig, rel):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[1] cliente HidroWeb")
    client = Client(user, pwd, raw / "openapi.json")

    print(f"[2] inventário da estação {a.station}")
    inv = inventory(client, a.station, raw, a.refresh)
    start = a.start
    if start is None:
        meta = (inv.get("items") or [{}])[0]
        d0 = meta.get(INV_START[a.kind]) or ""
        start = int(d0[:4]) if d0[:4].isdigit() else 1990
    print(f"    período pedido: {start}-{a.end}")

    print(f"[3] série {a.kind} ({ROUTES[a.kind]})")
    items = fetch_years(client, a.station, a.kind, range(start, a.end + 1),
                        raw, a.refresh)

    print("[4] padronização")
    s = items_to_daily(items, a.kind, a.consistency)
    out_csv = ser / f"{a.kind}_{a.station}.csv"
    s.to_frame().to_csv(out_csv, sep=";", decimal=",", index_label="Data",
                        date_format="%d/%m/%Y")
    print(f"    {out_csv}")

    print("[5] relatório e figuras")
    txt = report(s, items, a.kind, a.station, inv)
    (rel / f"{a.kind}_resumo.txt").write_text(txt, encoding="utf-8")
    figures(s, a.kind, a.station, fig)
    print("\n" + txt)
    print(f"\nconcluído em {time.time() - t0:.0f} s -> {base}")
    return s


if __name__ == "__main__":
    main()
