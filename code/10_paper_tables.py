"""Stage 10: write the paper's LaTeX tables from results/ -> results/tables/*.tex"""
import re
import numpy as np, pandas as pd, helpers as h

OUT = h.RESULTS / "tables"
OUT.mkdir(parents=True, exist_ok=True)
read = lambda f, **kw: pd.read_csv(h.RESULTS / f, **kw)

def cell(v):
    """Integers with thousands separators, other numbers with three decimals, text made LaTeX-safe."""
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3f}".replace("-0.000", "0.000")
    return re.sub(r"(\d{4})-(\d{4})", r"\1--\2", str(v)).replace(">=", "$\\geq$") #year ranges, >=


def write(df, name):
    """A booktabs-free tabular (plain \\hline rules), first column left-aligned, the others right-aligned."""
    rows = [" & ".join(map(str, df.columns))] + [" & ".join(map(cell, r)) for r in df.itertuples(index=False)]
    tex = "\\begin{tabular}{l" + "r" * (df.shape[1] - 1) + "}\n\\hline\n" + rows[0] + " \\\\\n\\hline\n"
    (OUT / f"{name}.tex").write_text(tex + " \\\\\n".join(rows[1:]) + " \\\\\n\\hline\n\\end{tabular}\n")


# Table 1 from raw FAOSTAT rows to the analysis panel (stage 2)
log = read("cleaning_log.csv")
log["step"] = log.step.str[0].str.upper() + log.step.str[1:]
write(log.rename(columns={"step": "Cleaning step", "rows": "Rows"}), "tab_cleaning")

# Table 2 pooled models: out-of-sample R^2 under three validation schemes (stages 4 and 6)
lin = read("linear_models.csv").set_index("model").loc[
    ["OLS - Both", "Ridge - ENSO only", "Ridge - Weather only", "Ridge - Both",
     "Ridge - core + squares and interactions"], ["k-fold", "country-out", "expanding"]]
lin.index = ["OLS, all 19 features", "Ridge, El Niño only", "Ridge, weather only", "Ridge, all features",
             "Ridge, 4 core features, squared + interactions"]
nonlin = read("pooled_models.csv", index_col=0).drop(index="Ridge")
write(pd.concat([lin, nonlin]).rename_axis("Model").reset_index()
      .rename(columns={"k-fold": "5-fold", "country-out": "Leave-country-out", "expanding": "Expanding window"}),
      "tab_pooled")

# Table 3, per-country ridge against the shuffled null, and the alternative target (stage 5)
sk = read("country_skill.csv", index_col=0).join(read("country_skill_robustness.csv", index_col=0)[["skill_dlog", "p_dlog"]])
write(sk.nlargest(6, "skill")[["skill", "null_95", "p", "skill_dlog", "p_dlog"]].rename_axis("Country").reset_index()
      .rename(columns={"skill": "Skill", "null_95": "Null 95\\%", "p": "$p$",
                       "skill_dlog": "Skill, $\\Delta$", "p_dlog": "$p$, $\\Delta$"}), "tab_countries")

# Table 4 Kenya: every regression model against its own shuffled null (stages 6 and 7)
gp = read("gp_kenya_test.csv", index_col=0).iloc[:, 0].rename("Gaussian process, hottest day only")
write(pd.concat([read("kenya_models.csv", index_col=0), gp.to_frame().T])[["skill", "null_95", "p"]]
      .rename_axis("Model").reset_index().rename(columns={"skill": "Skill", "null_95": "Null 95\\%", "p": "$p$"}),
      "tab_kenya_models")

# Table 5 Kenya: flagging bad years, logistic regression against a shuffled null (stage 9)
cl = read("kenya_classification_tests.csv", index_col=0)
cl["Survives Bonferroni"] = np.where(cl.p < .05 / 6, "yes", "no") # stage 9 runs six tests on Kenya
cl.index = ["Same season: hottest day", "Year ahead: El Niño peak + past rains", "All 19 features",
            "El Niño peak only", "Last year's yield only"]
write(cl[["AUC", "null_95", "p", "Survives Bonferroni"]].rename_axis("Information used").reset_index()
      .rename(columns={"null_95": "Null 95\\%", "p": "$p$"}), "tab_kenya_classification")

print("tables written to", OUT, ":", ", ".join(sorted(p.name for p in OUT.glob("*.tex"))))
