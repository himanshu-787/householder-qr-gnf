"""
Generate a publication-grade academic PDF report for HQR-GNF using
data directly loaded from experiment logs, matplotlib-rendered display
equations (offline-safe), embedded high-DPI figures, and headless Edge PDF export.
"""

import base64
import html
import io
import json
import os
import subprocess
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")
LOGS_DIR = os.path.join(PROJECT_ROOT, "experiments", "logs")
FIGS_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures")
SCRATCH_HTML = os.path.join(DOCS_DIR, "_report_build.html")
OUTPUT_PDF = os.path.join(DOCS_DIR, "HQR_GNF_Research_Report.pdf")

EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def img_to_data_uri(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_math_svg(latex: str, fontsize: int = 13) -> str:
    """Render a LaTeX math expression to inline SVG via matplotlib mathtext."""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"${latex}$",
        fontsize=fontsize,
        ha="center",
        va="center",
        color="#0f172a",
        usetex=False,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    svg = buf.getvalue().decode("utf-8")
    # Strip XML declaration so SVG embeds cleanly inside HTML5
    if "<?xml" in svg:
        svg = svg[svg.find("<svg"):]
    return svg


def fmt_sci(val: float) -> str:
    if val == 0.0:
        return "0.00"
    return f"{val:.2e}"


def build_sweep_rows(df: pd.DataFrame) -> str:
    rows = []
    for _, r in df.iterrows():
        ok = bool(r["success"])
        badge = (
            '<span class="badge badge-ok">CONVERGED</span>'
            if ok
            else '<span class="badge badge-fail">STALLED</span>'
        )
        row_cls = "row-highlight" if "HQR-GNF" in str(r["algorithm"]) else ""
        rows.append(
            f'<tr class="{row_cls}">'
            f'<td class="mono">{float(r["target_kappa"]):.0e}</td>'
            f'<td>{html.escape(str(r["algorithm"]))}</td>'
            f'<td>{badge}</td>'
            f'<td class="mono">{int(r["iterations"])}</td>'
            f'<td class="mono">{fmt_sci(float(r["final_residual_norm"]))}</td>'
            f'<td class="mono">{fmt_sci(float(r["final_grad_norm"]))}</td>'
            f'<td class="mono">{float(r["elapsed_time"]):.4f} s</td>'
            f'<td class="mono">{html.escape(str(r["status"]))}</td>'
            f"</tr>"
        )
    return "\n".join(rows)


def build_physical_rows(phys: dict) -> str:
    rows = []
    label_map = {
        "1D_Nonlinear_BVP": "1D Elliptic BVP",
        "2D_EIT_Reconstruction": "2D EIT (16-Ch)",
    }
    for bench_key, algo_dict in phys.items():
        bench_label = label_map.get(bench_key, bench_key)
        for algo_name, d in algo_dict.items():
            ok = bool(d["success"])
            badge = (
                '<span class="badge badge-ok">CONVERGED</span>'
                if ok
                else '<span class="badge badge-fail">STALLED</span>'
            )
            row_cls = "row-highlight" if "HQR-GNF" in algo_name else ""
            kappa_val = d.get("max_condition_number", 1.0)
            kappa_str = f"{kappa_val:.2e}" if kappa_val and kappa_val > 1.0 else "N/A"
            rows.append(
                f'<tr class="{row_cls}">'
                f'<td>{html.escape(bench_label)}</td>'
                f'<td>{html.escape(algo_name)}</td>'
                f'<td>{badge}</td>'
                f'<td class="mono">{int(d["iterations"])}</td>'
                f'<td class="mono">{fmt_sci(float(d["final_residual_norm"]))}</td>'
                f'<td class="mono">{fmt_sci(float(d["final_grad_norm"]))}</td>'
                f'<td class="mono">{kappa_str}</td>'
                f'<td class="mono">{float(d["elapsed_time"]):.4f} s</td>'
                f"</tr>"
            )
    return "\n".join(rows)


def main() -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)

    df_sweep = pd.read_csv(os.path.join(LOGS_DIR, "conditioning_sweep.csv"))
    with open(os.path.join(LOGS_DIR, "physical_benchmarks.json"), "r", encoding="utf-8") as f:
        phys_data = json.load(f)

    fig_sweep = img_to_data_uri(os.path.join(FIGS_DIR, "conditioning_sweep.png"))
    fig_conv = img_to_data_uri(os.path.join(FIGS_DIR, "convergence_comparison.png"))
    fig_phys = img_to_data_uri(os.path.join(FIGS_DIR, "physical_inversion.png"))

    # Pre-render core mathematical display equations as crisp offline SVGs
    eq_obj = render_math_svg(
        r"\min_{x \in \mathbb{R}^n}\; f(x) = \frac{1}{2}\|F(x) - y^\delta\|_2^2, \quad F: \mathbb{R}^n \to \mathbb{R}^m,\; m \geq n"
    )
    eq_normal = render_math_svg(
        r"(J_k^T J_k)\, p_k = -J_k^T r_k \quad \Longrightarrow \quad \kappa(J_k^T J_k) = (\kappa(J_k))^2"
    )
    eq_kantorovich = render_math_svg(
        r"\sigma_k \geq \frac{4\kappa(J_k^T J_k)}{(\kappa(J_k^T J_k) + 1)^2} \approx \frac{4}{\kappa(J_k)^2} \to 0 \;\; (\kappa \to \infty)"
    )
    eq_qr = render_math_svg(
        r"J(x_k) = [Q_{k,1}\;\; Q_{k,2}]\, [\hat{R}_k;\; 0] = Q_{k,1}\hat{R}_k, \quad \kappa(\hat{R}_k) = \kappa(J(x_k))"
    )
    eq_reflector = render_math_svg(
        r"H_j = I - \gamma_j u_j u_j^T, \;\; \gamma_j = \frac{2}{u_j^T u_j}, \quad H_j v = v - \gamma_j u_j (u_j^T v)"
    )
    eq_ode = render_math_svg(
        r"\dot{x}(t) = -\hat{R}(x(t))^{-1} Q_1(x(t))^T r(x(t)), \quad \frac{d\mathcal{V}}{dt} = -\|Q_1(x(t))^T r(x(t))\|_2^2 \leq 0"
    )
    eq_bvp = render_math_svg(
        r"-\frac{d}{ds}\left(a(s)\frac{du}{ds}\right) + u^3 = g(s), \quad s \in (0,1), \quad u(0)=u(1)=0"
    )

    sweep_rows_html = build_sweep_rows(df_sweep)
    physical_rows_html = build_physical_rows(phys_data)

    # Highlight subset table (kappas 1e2, 1e6, 1e8, 1e12, 1e14 for compact overview)
    generated_date = datetime.now().strftime("%B %d, %Y")

    html_doc = rf"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>HQR-GNF Research &amp; Technical Handover Report</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 17mm 14mm;
    @bottom-center {{
      content: "HQR-GNF Research Report  •  Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    margin: 0;
    @bottom-center {{ content: ""; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 9.6pt;
    line-height: 1.52;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}

  /* Cover Page */
  .cover {{
    width: 100%;
    min-height: 296mm;
    background: linear-gradient(155deg, #0f172a 0%, #1e293b 52%, #075985 100%);
    color: #f8fafc;
    padding: 26mm 22mm 22mm 22mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover-tag {{
    display: inline-block;
    background: rgba(56, 189, 248, 0.18);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #7dd3fc;
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 16px;
  }}
  .cover h1 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 24pt;
    line-height: 1.22;
    margin: 0 0 14px 0;
    color: #ffffff;
    font-weight: 700;
  }}
  .cover-subtitle {{
    font-size: 11.5pt;
    color: #cbd5e1;
    max-width: 155mm;
    line-height: 1.55;
    margin-bottom: 24px;
  }}
  .cover-divider {{
    width: 72px;
    height: 4px;
    background: #38bdf8;
    border-radius: 2px;
    margin: 18px 0 26px 0;
  }}
  .cover-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px;
    padding: 16px 18px;
    margin-top: 10px;
  }}
  .cover-meta-label {{
    font-size: 7.5pt;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 3px;
  }}
  .cover-meta-val {{
    font-size: 9.5pt;
    font-weight: 600;
    color: #f1f5f9;
    word-break: break-word;
  }}
  .cover-abstract {{
    background: rgba(255, 255, 255, 0.06);
    border-left: 3.5px solid #38bdf8;
    padding: 14px 16px;
    border-radius: 0 8px 8px 0;
    font-size: 9.4pt;
    color: #e2e8f0;
    line-height: 1.58;
  }}
  .cover-footer {{
    border-top: 1px solid rgba(148, 163, 184, 0.25);
    padding-top: 12px;
    display: flex;
    justify-content: space-between;
    font-size: 8.5pt;
    color: #94a3b8;
  }}

  /* Typography & Sections */
  h2 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 14.5pt;
    color: #0f172a;
    border-bottom: 2px solid #0284c7;
    padding-bottom: 5px;
    margin: 18px 0 10px 0;
    page-break-after: avoid;
  }}
  h2:first-child {{ margin-top: 0; }}
  h3 {{
    font-size: 11pt;
    color: #0369a1;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 8px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 10px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3.5px; }}
  .mono, code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.4pt;
  }}
  code {{
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}

  /* Callouts & Equations */
  .callout {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0284c7;
    border-radius: 6px;
    padding: 10px 13px;
    margin: 10px 0;
    break-inside: avoid;
  }}
  .callout-warn {{
    background: #fffbeb;
    border-color: #fde68a;
    border-left-color: #d97706;
  }}
  .callout-ok {{
    background: #f0fdf4;
    border-color: #bbf7d0;
    border-left-color: #16a34a;
  }}
  .callout-title {{
    font-weight: 700;
    font-size: 9.2pt;
    margin-bottom: 4px;
    color: #0f172a;
  }}
  .eq-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 12px;
    margin: 8px 0;
    text-align: center;
    break-inside: avoid;
  }}
  .eq-box svg {{ max-width: 100%; height: auto; }}

  /* KPI Cards */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 12px 0;
    break-inside: avoid;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #0284c7;
    border-radius: 6px;
    padding: 10px 11px;
  }}
  .kpi-num {{
    font-size: 14pt;
    font-weight: 800;
    color: #0369a1;
    line-height: 1.15;
  }}
  .kpi-lbl {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 3px;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 12px 0;
    font-size: 8.1pt;
  }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; }}
  th {{
    background: #0f172a;
    color: #f8fafc;
    font-weight: 600;
    text-align: left;
    padding: 6px 7px;
    border: 1px solid #0f172a;
  }}
  td {{
    padding: 4.5px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: middle;
  }}
  tbody tr:nth-child(even) {{ background: #f8fafc; }}
  tbody tr.row-highlight {{ background: #e0f2fe; font-weight: 600; }}

  .badge {{
    display: inline-block;
    padding: 1.5px 6px;
    border-radius: 999px;
    font-size: 7pt;
    font-weight: 700;
    letter-spacing: 0.03em;
  }}
  .badge-ok {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}

  /* Figures */
  .figure {{
    margin: 12px 0;
    text-align: center;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px;
    background: #ffffff;
    break-inside: avoid;
  }}
  .figure img {{
    width: 100%;
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .figure-cap {{
    font-size: 8.3pt;
    color: #475569;
    margin-top: 6px;
    text-align: left;
    line-height: 1.4;
  }}

  .code-block {{
    background: #0f172a;
    color: #e2e8f0;
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.7pt;
    padding: 8px 10px;
    border-radius: 6px;
    white-space: pre-wrap;
    line-height: 1.38;
    margin: 6px 0;
    break-inside: avoid;
  }}
  .compact-sec h3 {{ margin: 8px 0 4px 0; }}
  .compact-sec p {{ margin-bottom: 5px; font-size: 9pt; line-height: 1.42; }}
  .compact-sec table {{ margin: 5px 0 7px 0; font-size: 7.7pt; }}
  .compact-sec th, .compact-sec td {{ padding: 3px 6px; }}
  .compact-sec .code-block {{ font-size: 7.4pt; line-height: 1.32; padding: 6px 9px; margin: 4px 0; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<section class="cover">
  <div>
    <div class="cover-tag">Research &amp; Technical Project Report • Non-Convex Optimization</div>
    <h1>Backward-Stable Householder-QR Preconditioned Gauss-Newton Dynamical Systems for Severely Ill-Conditioned Non-Linear Inverse Problems</h1>
    <div class="cover-subtitle">
      Synthesizing Classical Non-Convex Optimization Convergence Theory with Matrix-Free Householder Factorizations and Continuous-Time Recurrent Neural Dynamics from the IIT Indore GIAN Course
    </div>
    <div class="cover-divider"></div>

    <div class="cover-abstract">
      <strong>Abstract —</strong> Non-linear least squares formulations arising in scientific inversion and parameter estimation routinely suffer from severe Jacobian ill-conditioning. Classical second-order approaches solve the linearized subproblem via normal equations <em>(J<sup>T</sup>J)p = &minus;J<sup>T</sup>r</em>, which squares the condition number to <em>&kappa;(J<sup>T</sup>J) = &kappa;(J)<sup>2</sup></em> and rapidly exhausts IEEE-754 double-precision arithmetic. This project develops <strong>HQR-GNF</strong>, a software-verified discrete and continuous-time optimization framework built on matrix-free Householder QR factorizations with Blue&rsquo;s scaling and Armijo backtracking. Across a 49-run synthetic conditioning sweep (&kappa; &isin; [10<sup>2</sup>, 10<sup>14</sup>]) and two physical inverse problems (1D Non-Linear Elliptic BVP and 2D Electrical Impedance Tomography), HQR-GNF preserves <em>&kappa;(R&#770;) = &kappa;(J)</em>, eliminates condition squaring, and converges consistently where first-order gradient methods stall.
    </div>
  </div>

  <div>
    <div class="cover-grid">
      <div>
        <div class="cover-meta-label">Author / Student</div>
        <div class="cover-meta-val">Himanshu (Undergraduate CSE)</div>
      </div>
      <div>
        <div class="cover-meta-label">Project Identifier</div>
        <div class="cover-meta-val">HQR-GNF (v0.1.0)</div>
      </div>
      <div>
        <div class="cover-meta-label">Academic Foundation</div>
        <div class="cover-meta-val">Non-Convex Optimization + GIAN Course (IIT Indore, June 2025)</div>
      </div>
      <div>
        <div class="cover-meta-label">Report Date</div>
        <div class="cover-meta-val">{generated_date}</div>
      </div>
      <div>
        <div class="cover-meta-label">GitHub Repository</div>
        <div class="cover-meta-val">https://github.com/himanshu-787/householder-qr-gnf</div>
      </div>
      <div>
        <div class="cover-meta-label">Verification Status</div>
        <div class="cover-meta-val">21 / 21 Pytest Tests Passing • 10 Milestone Commits (main: 8aa9e3e)</div>
      </div>
    </div>

    <div class="cover-footer" style="margin-top: 18px;">
      <span>Department of Computer Science &amp; Engineering</span>
      <span>Python 3.11 • NumPy • SciPy • FastAPI • Docker • GitHub Actions</span>
    </div>
  </div>
</section>

<!-- ==================== SECTION 1: EXECUTIVE SUMMARY ==================== -->
<h2>1. Executive Summary &amp; Academic Traceability</h2>
<p>
  This report documents the end-to-end mathematical derivation, modular software implementation, experimental validation, and deployment engineering of <strong>HQR-GNF</strong> (<em>Householder-QR Preconditioned Gauss-Newton Flow</em>). Rather than treating optimization as a black-box empirical routine, the project establishes a rigorous bridge between undergraduate coursework in <strong>Non-Convex Optimization</strong> and advanced matrix-dynamical theory from the <strong>GIAN Course on Solving Linear Systems and Computing Generalized Inverses Using Recurrent Neural Networks</strong> (IIT Indore).
</p>

<div class="kpi-row">
  <div class="kpi">
    <div class="kpi-num">21 / 21</div>
    <div class="kpi-lbl">Pytest Unit, Math &amp; API Tests Passing (1.55 s)</div>
  </div>
  <div class="kpi">
    <div class="kpi-num">49 Runs</div>
    <div class="kpi-lbl">Conditioning Sweep Across 7 Optimizers (&kappa;: 10<sup>2</sup>&rarr;10<sup>14</sup>)</div>
  </div>
  <div class="kpi">
    <div class="kpi-num">4nm Flops</div>
    <div class="kpi-lbl">Matrix-Free Residual Projection Without Forming Q</div>
  </div>
  <div class="kpi">
    <div class="kpi-num">10 Commits</div>
    <div class="kpi-lbl">Incremental Milestones Pushed to GitHub (main)</div>
  </div>
</div>

<table>
  <thead>
    <tr>
      <th>Coursework Source</th>
      <th>Core Theoretical Concept</th>
      <th>Role in HQR-GNF Research Engine</th>
      <th>Implementing Module</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Classroom Notes</strong> (pp. 17&ndash;25)</td>
      <td>Normal equations <code>A^T A x = A^T b</code>, Rank-Nullity, condition squaring</td>
      <td>Identifies why classical Gauss-Newton squares <code>&kappa;(J)</code> to <code>&kappa;(J)^2</code></td>
      <td class="mono">hqr_gnf/baselines.py</td>
    </tr>
    <tr>
      <td><strong>Classroom Notes</strong> (pp. 4, 8&ndash;15)</td>
      <td>Steepest descent zig-zagging, Kantorovich bound, Armijo backtracking</td>
      <td>Provides first-order baselines and certified step-length acceptance</td>
      <td class="mono">hqr_gnf/line_search.py</td>
    </tr>
    <tr>
      <td><strong>GIAN IIT Indore</strong> (Slides 29&ndash;59)</td>
      <td>Householder reflectors, Blue&rsquo;s scaling, Wilkinson backward stability</td>
      <td>Preserves <code>&kappa;(R&#770;) = &kappa;(J)</code> and protects <code>||x||_2</code> from underflow/overflow</td>
      <td class="mono">hqr_gnf/householder.py</td>
    </tr>
    <tr>
      <td><strong>GIAN IIT Indore</strong> (Slides 43&ndash;50, 69&ndash;79)</td>
      <td>Matrix-free <code>QB</code> in <code>4nm</code> flops; rectangular QR least squares</td>
      <td>Projects residual <code>Q^T r</code> in linear memory <code>O(mn)</code> without storing <code>Q</code></td>
      <td class="mono">hqr_gnf/optimizer.py</td>
    </tr>
    <tr>
      <td><strong>GIAN IIT Indore</strong> (Slides 1&ndash;4)</td>
      <td>Continuous-time Recurrent Neural Networks (GNN / ZNN ODE flows)</td>
      <td>Adaptive RK45 continuous flow guaranteeing Lyapunov energy decay</td>
      <td class="mono">hqr_gnf/dynamical_system.py</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 2: MATHEMATICAL FORMULATION ==================== -->
<h2>2. Mathematical Formulation &amp; Theoretical Analysis</h2>

<h3>2.1 Non-Convex Least Squares Objective &amp; Non-Convexity Source</h3>
<p>
  Consider the unconstrained non-linear least squares optimization problem arising in physical parameter inversion and model calibration:
</p>
<div class="eq-box">{eq_obj}</div>
<p>
  where <code>r(x) = F(x) &minus; y<sup>&delta;</sup></code> is the residual vector. Its exact gradient and Hessian are given by
  <code>&nabla;f(x) = J(x)<sup>T</sup> r(x)</code> and <code>&nabla;&sup2;f(x) = J(x)<sup>T</sup> J(x) + &Sigma; r<sub>i</sub>(x) &nabla;&sup2;r<sub>i</sub>(x)</code>, where <code>J(x) = &nabla;F(x) &isin; &#8477;<sup>m&times;n</sup></code> is the Fr&eacute;chet Jacobian. Non-convexity enters both through non-linear parameter coupling in <code>F(x)</code> and the residual-curvature matrix <code>S(x) = &Sigma; r<sub>i</sub>(x) &nabla;&sup2;r<sub>i</sub>(x)</code>, which can introduce negative eigenvalues and non-isolated stationary points.
</p>

<h3>2.2 The Normal Equations Conditioning Pathology</h3>
<p>
  Linearizing <code>F(x_k + p) &approx; F(x_k) + J_k p</code> and applying the First-Order Necessary Condition (FONC) yields the classical Gauss-Newton normal equations:
</p>
<div class="eq-box">{eq_normal}</div>
<p>
  As shown in the Kantorovich convergence analysis (Classroom Notes, pp. 11&ndash;13), the contraction factor <code>&sigma;_k</code> of first-order steepest descent on quadratic subproblems degrades inversely with the squared condition number:
</p>
<div class="eq-box">{eq_kantorovich}</div>
<p>
  In IEEE-754 double precision (<code>&epsilon;<sub>mach</sub> &approx; 1.11 &times; 10<sup>-16</sup></code>), whenever <code>&kappa;(J<sub>k</sub>) &ge; 10<sup>8</sup></code>, normal equations yield <code>&kappa;(J<sub>k</sub><sup>T</sup> J<sub>k</sub>) &ge; 10<sup>16</sup></code>, losing significant digits to catastrophic floating-point cancellation.
</p>

<h3>2.3 Proposed Householder-QR Preconditioning &amp; Continuous Neural Flow</h3>
<p>
  Instead of forming <code>J_k^T J_k</code>, HQR-GNF computes a thin orthogonal-triangular factorization via <code>n</code> elementary Householder reflections, avoiding explicit instantiation of the <code>m &times; m</code> orthogonal matrix <code>Q_k</code>:
</p>
<div class="eq-box">{eq_qr}</div>
<div class="eq-box">{eq_reflector}</div>
<p>
  Because orthogonal matrices are 2-norm isometries, <code>&sigma;<sub>i</sub>(R&#770;<sub>k</sub>) = &sigma;<sub>i</sub>(J<sub>k</sub>)</code> for all <code>i</code>, ensuring <strong><code>&kappa;(R&#770;<sub>k</sub>) = &kappa;(J<sub>k</sub>)</code></strong>. Each column norm is evaluated using <strong>Blue&rsquo;s scaling</strong> (<code>&beta; = max<sub>i</sub> |x<sub>i</sub>|</code>, <code>||x||<sub>2</sub> = &beta; ||x/&beta;||<sub>2</sub></code>) to prevent underflow at <code>10<sup>-120</sup></code> and overflow at <code>10<sup>+120</sup></code>. Extending to continuous-time GIAN neural dynamics yields a dissipative ODE flow with guaranteed monotonic Lyapunov decrease along trajectories:
</p>
<div class="eq-box">{eq_ode}</div>

<div class="callout callout-ok">
  <div class="callout-title">Key Complexity &amp; Stability Summary</div>
  Householder QR factorization requires <code>~ 2mn^2 &minus; (2/3)n^3</code> flops, matrix-free projection <code>c = Q^T r</code> requires <code>4mn</code> flops, and back-substitution <code>R&#770;_k p_k = &minus;c&#770;_k</code> takes <code>n^2</code> flops—maintaining <code>O(mn)</code> storage and Wilkinson backward stability <code>||E||_2 / ||J||_2 &le; c&middot;n&middot;&epsilon;_mach</code>.
</div>

<!-- ==================== SECTION 3: SYSTEM ARCHITECTURE ==================== -->
<div class="page-break"></div>
<h2>3. Software Architecture &amp; Engineering Design</h2>
<p>
  The software platform follows a clean, decoupled 6-layer architecture designed for reproducibility, mathematical rigor, and live interactive demonstration.
</p>

<div class="figure">
  <svg viewBox="0 0 820 330" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>
    <!-- Layer 1 -->
    <rect x="20" y="12" width="370" height="58" rx="8" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.5"/>
    <text x="205" y="34" text-anchor="middle" font-size="11" font-weight="700" fill="#0c4a6e">Presentation Layer: Web Dashboard (ui/index.html)</text>
    <text x="205" y="52" text-anchor="middle" font-size="9.5" fill="#0369a1">Tailwind CSS • Plotly.js Interactive Charts • KaTeX Math</text>

    <rect x="430" y="12" width="370" height="58" rx="8" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5"/>
    <text x="615" y="34" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">Experiment CLI (experiments/run_all.py)</text>
    <text x="615" y="52" text-anchor="middle" font-size="9.5" fill="#334155">Automated 49-Run Conditioning Sweep &amp; Matplotlib Plotter</text>

    <!-- Layer 2 -->
    <rect x="20" y="96" width="370" height="56" rx="8" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
    <text x="205" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#164e63">FastAPI REST Service (api/main.py, schemas.py)</text>
    <text x="205" y="136" text-anchor="middle" font-size="9.5" fill="#0e7490">/health • /api/algorithms • /api/experiments/run • /api/results/sweep</text>

    <!-- Layer 3 -->
    <rect x="20" y="178" width="500" height="72" rx="8" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.8"/>
    <text x="270" y="200" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14532d">Core Mathematical Engine (hqr_gnf/)</text>
    <text x="270" y="218" text-anchor="middle" font-size="9.2" fill="#166534">householder.py (Blue's Norm, Reflectors, Back-Sub) • line_search.py (Armijo)</text>
    <text x="270" y="234" text-anchor="middle" font-size="9.2" fill="#166534">optimizer.py (HouseholderGaussNewton) • dynamical_system.py (RK45 Neural Flow)</text>

    <rect x="540" y="178" width="260" height="72" rx="8" fill="#fff7ed" stroke="#ea580c" stroke-width="1.5"/>
    <text x="670" y="200" text-anchor="middle" font-size="11" font-weight="700" fill="#7c2d12">Baselines (hqr_gnf/baselines.py)</text>
    <text x="670" y="218" text-anchor="middle" font-size="9" fill="#9a3412">LM Normal Eq. • Steepest Descent</text>
    <text x="670" y="234" text-anchor="middle" font-size="9" fill="#9a3412">Polyak Momentum • ADAM • SciPy-LM</text>

    <!-- Layer 4 -->
    <rect x="20" y="272" width="500" height="48" rx="8" fill="#faf5ff" stroke="#9333ea" stroke-width="1.5"/>
    <text x="270" y="293" text-anchor="middle" font-size="11" font-weight="700" fill="#581c87">Benchmark Inverse Problems (benchmarks/)</text>
    <text x="270" y="309" text-anchor="middle" font-size="9.2" fill="#6b21a8">synthetic.py (&kappa;: 10^2&ndash;10^15) • bvp_1d.py (Elliptic PDE) • eit_2d.py (16-Ch EIT)</text>

    <rect x="540" y="272" width="260" height="48" rx="8" fill="#f8fafc" stroke="#475569" stroke-width="1.5"/>
    <text x="670" y="293" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">Artifacts &amp; Verification</text>
    <text x="670" y="309" text-anchor="middle" font-size="9" fill="#334155">JSON/CSV Logs • PNG Figures • 21 Pytests</text>

    <!-- Arrows -->
    <line x1="205" y1="70" x2="205" y2="95" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="205" y1="152" x2="205" y2="177" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="615" y1="70" x2="615" y2="177" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="480" y1="70" x2="360" y2="177" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="270" y1="250" x2="270" y2="271" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
    <line x1="670" y1="250" x2="670" y2="271" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
  </svg>
  <div class="figure-cap"><strong>Figure 1:</strong> Six-layer modular software architecture connecting the web dashboard, FastAPI service, Householder QR optimization core, baseline solvers, and physical inverse problem testbeds.</div>
</div>

<!-- ==================== SECTION 4: EXPERIMENTAL RESULTS ==================== -->
<h2>4. Experimental Validation &amp; Observed Results</h2>

<h3>4.1 Experiment 1: Controllable Ill-Conditioned Non-Linear Sweep (&kappa; = 10<sup>2</sup> &rarr; 10<sup>14</sup>)</h3>
<p>
  Using <code>IllConditionedNonlinearBenchmark</code> (<code>m = 40</code>, <code>n = 15</code>, <code>nonlin_scale = 0.5</code>, Gaussian measurement noise <code>&sigma; = 10<sup>-4</sup></code>, <code>seed = 42</code>, <code>max_iter = 60</code>), all 7 algorithms were executed across 7 orders of magnitude of target Jacobian condition number. Notice two direct empirical observations:
</p>
<ul>
  <li><strong>First-order breakdown:</strong> <code>SteepestDescent-Armijo</code>, <code>Polyak-Momentum</code>, and <code>ADAM</code> fail to reach gradient stationarity within 60 iterations at every condition level (<code>success = False</code>), stalling at residual norms between <code>5.09 &times; 10<sup>-2</sup></code> and <code>2.83 &times; 10<sup>-1</sup></code> due to valley zig-zagging.</li>
  <li><strong>Second-order resilience:</strong> <code>HQR-GNF (Proposed)</code> converges in 4&ndash;11 iterations down to the measurement noise floor (<code>~ 4.6 &times; 10<sup>-4</sup></code> for <code>&kappa; &le; 10<sup>12</sup></code> and <code>1.03 &times; 10<sup>-2</sup></code> at <code>&kappa; = 10<sup>14</sup></code>). Damped <code>LM-NormalEquations</code> also converges on this synthetic benchmark due to adaptive ridge regularization (<code>&lambda;</code>), while <code>Continuous-ODE-Flow</code> matches the same residual floor across all 7 conditioning levels.</li>
</ul>

<div class="figure">
  <img src="{fig_sweep}" alt="Conditioning Sweep">
  <div class="figure-cap"><strong>Figure 2:</strong> Conditioning spectrum sweep across 49 runs (<code>experiments/figures/conditioning_sweep.png</code>). (a) Residual norm resilience vs. target condition number &kappa;(J). (b) Wall-clock runtime comparison showing HQR-GNF executes in &lt; 0.009 s while continuous RK45 integration takes 0.13&ndash;0.22 s.</div>
</div>

<div class="figure">
  <img src="{fig_conv}" alt="Convergence Comparison">
  <div class="figure-cap"><strong>Figure 3:</strong> Iteration trajectories at critical condition number &kappa; = 10<sup>8</sup> (<code>experiments/figures/convergence_comparison.png</code>). HQR-GNF drops objective cost and gradient norm quadratically in 9 iterations, whereas Steepest Descent exhibits sawtooth gradient oscillations.</div>
</div>

<div class="page-break"></div>
<h3>4.2 Complete Conditioning Sweep Log (All 49 Observed Runs)</h3>
<table>
  <thead>
    <tr>
      <th>Target &kappa;(J)</th>
      <th>Algorithm</th>
      <th>Status</th>
      <th>Iters</th>
      <th>Final ||r||<sub>2</sub></th>
      <th>Final ||&nabla;f||<sub>2</sub></th>
      <th>Time</th>
      <th>Termination Reason</th>
    </tr>
  </thead>
  <tbody>
    {sweep_rows_html}
  </tbody>
</table>

<div class="page-break"></div>
<h3>4.3 Experiment 2: Physical Inverse Problems (1D Elliptic BVP &amp; 2D EIT)</h3>
<p>
  We evaluated all 7 optimizers on two non-linear physical inverse problems: (a) reconstructing the spatial diffusion coefficient <code>a(s)</code> in the 1D Elliptic BVP (<code>num_grid = 40</code>, <code>num_params = 10</code>, <code>noise = 10<sup>-4</sup></code>):
</p>
<div class="eq-box">{eq_bvp}</div>
<p>
  and (b) reconstructing interior conductivity perturbations on a 16-electrode circular 2D Electrical Impedance Tomography (EIT) domain (<code>num_params = 12</code>, <code>noise = 10<sup>-4</sup></code>). The table below reports the exact logged metrics, highlighting the <strong>measured effective condition numbers</strong>: on 1D BVP, normal equations square the Jacobian condition from <code>8.78 &times; 10<sup>4</sup></code> (HQR-GNF) to <code>7.36 &times; 10<sup>9</sup></code> (LM-NormalEquations); on 2D EIT, condition jumps from <code>1.28 &times; 10<sup>4</sup></code> to <code>1.63 &times; 10<sup>8</sup></code>, while HQR-GNF achieves both tighter residual and lower gradient norm in just 3 iterations.
</p>

<table>
  <thead>
    <tr>
      <th>Benchmark</th>
      <th>Algorithm</th>
      <th>Status</th>
      <th>Iters</th>
      <th>Final ||r||<sub>2</sub></th>
      <th>Final ||&nabla;f||<sub>2</sub></th>
      <th>Max Observed &kappa;</th>
      <th>Time</th>
    </tr>
  </thead>
  <tbody>
    {physical_rows_html}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_phys}" alt="Physical Inversion Results">
  <div class="figure-cap"><strong>Figure 4:</strong> Physical inverse problem reconstructions (<code>experiments/figures/physical_inversion.png</code>). (a) 1D Elliptic BVP spatial diffusion coefficient recovery <em>a(s)</em> vs. ground truth. (b) 2D EIT 16-channel boundary voltage fitting.</div>
</div>

<div class="callout callout-warn">
  <div class="callout-title">Observed Limitations &amp; Honest Scientific Findings</div>
  <ul>
    <li><strong>Continuous-ODE-Flow Stiffness Cost:</strong> Integrating the continuous neural ODE on the stiff 1D BVP required 1,889 RK45 evaluations and <code>166.02 s</code> (as each RHS evaluation solves an inner non-linear BVP root-find), compared to <code>0.0707 s</code> (4 iterations) for discrete HQR-GNF.</li>
    <li><strong>Damped LM Regularization Effect:</strong> On the synthetic benchmark with adaptive damping <code>&lambda;</code>, <code>LM-NormalEquations</code> avoided catastrophic failure even at <code>&kappa; = 10<sup>14</sup></code>, though at the cost of squaring the linear system&rsquo;s condition number (explicitly visible in the 1D BVP and 2D EIT <code>max_condition_number</code> columns).</li>
    <li><strong>Simulated Data Scope:</strong> All physical inverse tests use synthetically generated noisy observations (Gaussian noise <code>10<sup>-4</sup></code>) rather than laboratory hardware measurements.</li>
  </ul>
</div>

<!-- ==================== SECTION 5: QA, GIT & DEPLOYMENT ==================== -->
<div class="page-break compact-sec">
<h2>5. Software Quality, Testing, GitHub CI/CD &amp; Deployment</h2>

<h3>5.1 Automated Verification (Pytest Suite)</h3>
<p>
  All mathematical invariants, benchmark Jacobians, optimizer convergence guarantees, and FastAPI REST endpoints were verified via <code>pytest</code>. After the final source update, all <strong>21 tests passed in 1.55 seconds</strong>:
</p>
<div class="code-block">tests\test_api.py         .......  (7 tests: /health, /api/info, /api/algorithms, /api/benchmarks, /api/experiments/run, /api/results/sweep)
tests\test_benchmarks.py  ...      (3 tests: synthetic &amp; EIT analytical Jacobians vs finite differences, 1D BVP boundary solve)
tests\test_householder.py ......   (6 tests: Blue's norm at 1e-120 / 1e+120, reflector orthogonality, QR error &lt; 1e-13, kappa invariance, matrix-free Q^T, back-sub)
tests\test_optimizers.py  .....    (5 tests: strictly convex quadratic, Rosenbrock valley, kappa=1e8 convergence, Continuous ODE flow, baseline execution)
============================= 21 passed in 1.55s ==============================</div>

<h3>5.2 Version Control Milestones &amp; GitHub Integration</h3>
<p>
  The project is hosted at <code>https://github.com/himanshu-787/householder-qr-gnf</code> on branch <code>main</code> with 10 coherent milestone commits, automated GitHub Actions CI (<code>.github/workflows/ci.yml</code> testing Python 3.10 &amp; 3.11 plus Docker dry-run build), and container orchestration (<code>Dockerfile</code>, <code>docker-compose.yml</code>):
</p>
<table>
  <thead>
    <tr>
      <th>Commit</th>
      <th>Milestone Message</th>
      <th>Commit</th>
      <th>Milestone Message</th>
    </tr>
  </thead>
  <tbody>
    <tr><td class="mono">3ba2338</td><td>chore: initialize project development structure and configuration</td><td class="mono">e609bbc</td><td>feat: add automated experimental framework and plotting</td></tr>
    <tr><td class="mono">a704ee1</td><td>docs: add research specification, math foundations, architecture</td><td class="mono">890749c</td><td>test: add unit, mathematical, and integration test suite</td></tr>
    <tr><td class="mono">628e674</td><td>feat: implement backward-stable Householder QR and Blue&rsquo;s scaling</td><td class="mono">c97ad6c</td><td>feat: implement FastAPI backend and interactive dashboard</td></tr>
    <tr><td class="mono">27801a4</td><td>feat: implement HQR-GNF optimizer, neural ODE flow, baselines</td><td class="mono">4bad34c</td><td>ci: add GitHub Actions CI/CD and Docker containerization</td></tr>
    <tr><td class="mono">3f9b897</td><td>feat: implement synthetic, 1D BVP, and 2D EIT benchmarks</td><td class="mono">8aa9e3e</td><td>docs: add comprehensive README and faculty viva guide</td></tr>
  </tbody>
</table>

<h3>5.3 Local Execution Commands (Windows PowerShell)</h3>
<div class="code-block"># 1. Run all 21 mathematical, unit, and API tests
cd C:\Users\himan\.gemini\antigravity\scratch\householder-qr-gnf
pytest -v

# 2. Re-run the full experimental suite and regenerate plots
python experiments/run_all.py

# 3. Launch the interactive research dashboard &amp; FastAPI Swagger docs
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
# Dashboard: http://localhost:8000   |   Swagger API: http://localhost:8000/docs

# 4. Run via Docker Compose
docker-compose up --build</div>

  <div class="callout" style="margin-top: 8px; padding: 8px 12px;">
  <div class="callout-title">Faculty Demonstration &amp; Viva Summary</div>
  <ol style="margin-bottom: 2px;">
    <li><strong>Coursework Root:</strong> Normal equations <code>A^T A x = A^T b</code> square condition numbers (<code>&kappa;(A^T A) = &kappa;(A)^2</code>), and steepest descent suffers perpendicular zig-zagging bounded by the Kantorovich inequality.</li>
    <li><strong>GIAN Innovation:</strong> Householder QR factorization preserves <code>&kappa;(R&#770;) = &kappa;(J)</code>, applies <code>Q^T r</code> matrix-free in <code>4nm</code> flops, protects norms with Blue&rsquo;s scaling, and embeds directly into continuous-time GNN/ZNN Lyapunov flows.</li>
    <li><strong>Live Verification:</strong> Demonstrated via 21 passing tests, 49 reproducible conditioning runs, two physical inverse problems, and a live FastAPI + Plotly interactive workbench.</li>
  </ol>
</div>
</div>

</body>
</html>
"""

    with open(SCRATCH_HTML, "w", encoding="utf-8") as f:
        f.write(html_doc)

    if not os.path.exists(EDGE_PATH):
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE_PATH}")

    cmd = [
        EDGE_PATH,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUTPUT_PDF}",
        f"file:///{SCRATCH_HTML.replace(os.sep, '/')}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if os.path.exists(SCRATCH_HTML):
        os.remove(SCRATCH_HTML)

    print(f"PDF generated successfully: {OUTPUT_PDF}")
    print(f"Size: {os.path.getsize(OUTPUT_PDF)} bytes")


if __name__ == "__main__":
    main()
