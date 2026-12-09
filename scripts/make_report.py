"""Build the 2-page feasibility/status report (Word) from the saved result CSVs."""
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = "results/"
sen = pd.read_csv(R + "scale_Senate_walkforward.csv").set_index("model")
hou = pd.read_csv(R + "scale_House_walkforward.csv").set_index("model")
psen = pd.read_csv(R + "pilot_senate_walkforward.csv").set_index("model")
strict = pd.read_csv(R + "pilot_senate.csv").set_index("model")
key = {k: [i for i in sen.index if i.startswith(k)][0] for k in ["B0", "B1", "B2", "B3", "MA", "MB"]}
g = lambda df, k, c: df.loc[key[k], c]

doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.7); sec.top_margin = Inches(0.55); sec.bottom_margin = Inches(0.5)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(9.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(2); st.paragraph_format.space_before = Pt(0); st.paragraph_format.line_spacing = 1.0

def para(text="", bold_lead=None, size=None, align=None, after=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead); r.bold = True
        if size: r.font.size = Pt(size)
    r = p.add_run(text)
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p

def head(text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(1.5)
    r = p.add_run(text); r.bold = True; r.font.size = Pt(10.5); r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    pPr = p._p.get_or_add_pPr(); b = OxmlElement("w:pBdr"); bt = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "4"), ("space", "1"), ("color", "1F3A5F")): bt.set(qn("w:" + k), v)
    b.append(bt); pPr.append(b)

def bullet(text, lead=None):
    p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(1); p.paragraph_format.left_indent = Inches(0.2)
    if lead: p.add_run(lead).bold = True
    p.add_run(text); return p

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)

def table(rows, widths, header=True, size=8.5, bold_rows=()):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j]); c.text = ""
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val)); r.font.size = Pt(size)
            if (header and i == 0) or i in bold_rows: r.bold = True
            if header and i == 0: shade(c, "DCE6F1")
            if j > 0 and header and len(rows[0]) > 3 and i > 0 and widths[j] < 1.2: p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return t

f2 = lambda x: f"{x:.2f}"
# ---------- title
p = para("Predicting U.S. Congressional Voting Behavior with Machine Learning", size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
p.runs[0].bold = True
para("CS 6140 project: feasibility and status report  |  Arth Sindekar  |  November 2026", size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=3)

head("1. Problem and approach (revised after feedback)")
para("Roll-call prediction has been studied extensively (e.g. Henighan & Kravitz, ICML 2011; Patil et al., CoNLL 2019), so vote prediction itself is not the claim. "
     "The question is empirical: ", None)
doc.paragraphs[-1].add_run("how much does a legislator's own earlier voting history add beyond party and vote context, and does it help on defections "
     "(votes against the party's majority on that roll call)?").bold = True
para("Each model predicts a member's Yea/Nay before the vote. The party-majority vote on a roll call is known only afterwards, so it is used only to label "
     "defections and as a clearly marked oracle reference, never as an input. The same model is trained with and without personal-history features.")

head("2. Pipeline (implemented, scripts/ folder)")
bullet(" Voteview votes, members and roll calls (669 MB + 6 MB + 28 MB; 26.4M votes, 113,568 roll calls, 51,064 member-congress rows). Congresses 114–118 (2015–2024); the partial 119th is reserved.", "Data:")
bullet(" whole roll calls are sampled (nested, fixed seed) before joining; DuckDB streams the large CSV so it is never loaded whole. Label: Yea (cast 1–3) vs Nay (4–6); other codes dropped.", "Preprocess:")
bullet(" context (party, vote type, bill type, session, time in congress, chamber control, president's party) vs personal history from the previous congress "
       "only (NOMINATE scores, party loyalty, participation, tenure, freshman). An explicit column allowlist plus assertions excludes same-congress NOMINATE, prob and vote results.", "Features:")
bullet(" chronological by congress, so whole roll calls never cross splits; walk-forward: train 114–117, test 118. Separate Senate and House models.", "Split:")
bullet(" gradient-boosted trees (scikit-learn HistGradientBoosting), tiers A = context only, B = A + history, C = B + state, age.", "Models:")

head("3. Baselines and metrics (established)")
para("B0 always Yea; B1 party-only pre-vote rule (party × vote type, learned from training data); B2 logistic regression on previous-congress NOMINATE; "
     "B3 oracle party majority on that roll call (post-hoc, reference only). Metrics: accuracy (overall and on contested roll calls, <90% agreement), AUC, log loss, and "
     "defection recall, precision, false-defection rate and AUC.")

head("4. Status against the checklist")
rows = [["Item", "Status", "Evidence"],
        ["Problem, solution, pipeline formulated", "Done", "Sections 1–3; scripts/preprocess.py, run_models.py"],
        ["Datasets downloaded", "Done", "All Voteview CSVs in data/, row counts verified"],
        ["Baselines established", "Done", "B0–B3 implemented and evaluated (Table 1)"],
        ["Hardware", "Done", "Local Apple M3, 16 GB RAM; no cloud or GPU needed"],
        ["Code + pilot on smaller set", "Done", "Senate pilot: 96,213 rows (30% of roll calls); House pilot: 100,681 rows"],
        ["Run at ~700k rows", "Done", "Senate 333,127 + House 371,373 rows (16% of House roll calls)"],
        ["Literature table (papers, gaps)", "In progress", "Two verified starting points; systematic search pending"],
        ["Bill text; rolling within-congress history", "Not started", "Optional / planned extensions"]]
table(rows, [2.4, 0.9, 3.8])

head("5. Pilot results (test = congress 118, models trained on 114–117)")
S, H = sen, hou
rows = [["Model", "Senate acc.", "Senate defect. AUC", "House acc.", "House defect. AUC"],
        ["B0 always Yea", f2(g(S,'B0','acc')), f2(g(S,'B0','defect_auc')), f2(g(H,'B0','acc')), f2(g(H,'B0','defect_auc'))],
        ["B1 party-only pre-vote rule", f2(g(S,'B1','acc')), f2(g(S,'B1','defect_auc')), f2(g(H,'B1','acc')), f2(g(H,'B1','defect_auc'))],
        ["B2 NOMINATE logistic regression", f2(g(S,'B2','acc')), f2(g(S,'B2','defect_auc')), f2(g(H,'B2','acc')), f2(g(H,'B2','defect_auc'))],
        ["A. Context only (no history)", f2(g(S,'MA','acc')), f2(g(S,'MA','defect_auc')), f2(g(H,'MA','acc')), f2(g(H,'MA','defect_auc'))],
        ["B. Context + personal history", f2(g(S,'MB','acc')), f2(g(S,'MB','defect_auc')), f2(g(H,'MB','acc')), f2(g(H,'MB','defect_auc'))],
        ["B3 oracle (uses party's actual vote)", f2(g(S,'B3','acc')), "n/a", f2(g(H,'B3','acc')), "n/a"]]
table(rows, [2.5, 1.0, 1.25, 1.0, 1.25], bold_rows=(5,))
para(f"Table 1. Test sets: Senate {int(g(S,'B0','n')):,} votes ({int(g(S,'B0','n_defections')):,} defections); House {int(g(H,'B0','n')):,} votes ({int(g(H,'B0','n_defections')):,} defections). "
     "Single run, default hyperparameters, no confidence intervals yet.", size=8, after=2)
para(f"Personal history improves defection detection: Senate defection AUC {f2(g(S,'MA','defect_auc'))} to {f2(g(S,'MB','defect_auc'))} and recall {f2(g(S,'MA','defect_recall'))} to {f2(g(S,'MB','defect_recall'))} "
     f"(precision {f2(g(S,'MA','defect_precision'))} to {f2(g(S,'MB','defect_precision'))}, false-defection rate {f2(g(S,'MA','false_defect_rate'))} to {f2(g(S,'MB','false_defect_rate'))}); "
     f"House AUC {f2(g(H,'MA','defect_auc'))} to {f2(g(H,'MB','defect_auc'))}, recall {f2(g(H,'MA','defect_recall'))} to {f2(g(H,'MB','defect_recall'))}. "
     f"The gain costs some overall accuracy in the Senate ({f2(g(S,'MA','acc'))} to {f2(g(S,'MB','acc'))}), and precision stays low because defections are only about 7% of votes. "
     "The 30% Senate pilot showed the same pattern (defection AUC "
     f"{f2(g(psen,'MA','defect_auc'))} to {f2(g(psen,'MB','defect_auc'))}). These are preliminary signals, not conclusions.")

head("6. Hardware and timing (measured)")
para("Apple M3, 8 cores, 16 GB RAM, 80 GB free disk. For the ~700k-row run, preprocessing took about 1.2 s per chamber (DuckDB streaming the 669 MB votes file), each model fit about 3 s, "
     "and all seven models per chamber about 20–24 s. Peak memory was about 0.8 GB. The full 2015–2024 data (about 2.9M Yea/Nay rows) should take a few minutes "
     "and stay under roughly 4 GB (estimate, to be confirmed). LightGBM needs a system OpenMP library that is not installed, so scikit-learn's equivalent gradient boosting is used.")

head("7. Risks and concerns")
bullet(f" training on 114–116 only and testing on 118 failed (Senate accuracy about {f2(g(strict,'MA','acc'))}), because 114–116 had a Republican Senate majority and "
       "117–118 a Democratic majority and president, a combination unseen in training. The walk-forward protocol fixes this; more history may be needed to separate party from control.", "Regime shift:")
bullet(" defections are rare (about 7%), so precision is low; we report both missed and false defections.", "Class imbalance:")
bullet(" the House run uses 16% of roll calls and one seed. Next: full House data, repeated runs with bootstrap intervals over roll calls, light tuning on 117.", "Statistical strength:")
bullet(" literature table and the rolling within-congress history feature are the main remaining work; bill text stays optional.", "Remaining scope:")
para("Plan for the remaining weeks: literature table and gap statement (weeks 1–2); full-scope runs and tuning (3–4); rolling history, ablations and error analysis (5–6); optional bill text and write-up (7–8).", after=0)
doc.save("Feasibility_Status_Report.docx")
print("saved")
