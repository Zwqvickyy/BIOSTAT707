"""Editable Checkpoint 3 report text and PDF layout.

Edit the prose in report() and rerun checkpoint3; this file is never regenerated.
"""
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

OUT = Path("output/cp3")
THRESHOLD = 0.20

def net_benefit(y, flagged, threshold):
    y, flagged = np.asarray(y), np.asarray(flagged)
    return np.mean(flagged & (y == 1)) - np.mean(flagged & (y == 0)) * threshold / (1 - threshold)

def report(metrics, common_metrics, cal, subgroup, coef, cases, cv, diff_ci, ap, dca, sens, ppv, flagged, curves):
    styles = getSampleStyleSheet(); styles['BodyText'].leading = 13; styles['BodyText'].spaceAfter = 7
    styles.add(ParagraphStyle(name='SmallCell', fontSize=7, leading=9))
    story, text = [], []
    def para(s, style='BodyText'):
        story.append(Paragraph(escape(str(s)), styles[style])); text.append(str(s)+'\n')
    def heading(s): para(s, 'Heading2')
    def tab(df, caption, widths=None):
        para(caption)
        display = df.copy()
        for col in display:
            display[col] = display[col].map(lambda x: 'NA' if pd.isna(x) else f'{x:.3f}' if isinstance(x, (float, np.floating)) else str(x))
        rows = [[Paragraph(escape(str(x)), styles['SmallCell']) for x in display.columns]]
        rows += [[Paragraph(escape(str(x)), styles['SmallCell']) for x in row] for row in display.to_numpy()]
        t = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dcebf0')),('VALIGN',(0,0),(-1,-1),'TOP'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f7f8')]),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        story.extend([t, Spacer(1, 9)]); text.append(display.to_csv(index=False))
    def fig(name, caption):
        path=OUT/name; w,h=ImageReader(str(path)).getSize(); scale=min(460/w,340/h)
        story.append(Image(str(path), width=w*scale, height=h*scale)); para(caption)
    para('BIOSTAT 707 - Checkpoint 3', 'Title'); para('Wenqing Zhao')
    heading('AI-use statement')
    para('I used ChatGPT and Codex to help write and debug Python code, perform statistical calculations, and generate figures. I gave Codex specific instructions, including keeping my Checkpoint 1 and Checkpoint 2 files and existing R files unchanged, using the original fitted model, and extending the evaluation to sets B and C. I also used ChatGPT to help me understand the assignment requirements, review the code and results, and identify potential issues in the figures. Codex helped create the initial draft and structure of my PDF report, and I used Codex to incorporate my revisions into the final report.')
    para('AI helped me save time on repetitive tasks, organize data more efficiently, and understand unfamiliar statistical concepts. However, it sometimes misunderstood my instructions, which took additional time to correct. I also needed to manually review its outputs because its suggestions were not always correct or exactly what I wanted.')
    heading('3.1 Applying the model to set B and set C')
    b_summary = cal[cal['set'] == 'B'].iloc[0]
    c_summary = cal[cal['set'] == 'C'].iloc[0]
    para(f'The final Checkpoint 2 ridge logistic model (C = 0.01) and its fitted imputation, encoding and scaling were loaded without refitting. The same feature constructor and ordered 262 predictors were used for all three sets. RecordID and outcomes were checked for one-to-one alignment and non-overlap between sets. Only measurements from the first 48 hours in the intensive care unit (ICU) were used. Set B has {int(b_summary.n):,} stays and {int(b_summary.deaths)} deaths ({100*b_summary.prevalence:.2f}%); set C has {int(c_summary.n):,} stays and {int(c_summary.deaths)} deaths ({100*c_summary.prevalence:.2f}%).')
    heading('3.2 Discrimination')
    para('The area under the receiver operating characteristic curve (AUROC) measures ranking. Cross-validation (CV) uses held-out parts of Set A. Simplified Acute Physiology Score I (SAPS-I) and Sequential Organ Failure Assessment (SOFA) are the benchmark scores. Positive predictive value (PPV) is the fraction of flagged patients who died.')
    para('Table 1 reports discrimination on the available sample for each score; Table 2 uses a common sample, and Table 3 compares the final model with Set A cross-validation.')
    tab(metrics, 'Table 1. AUROC and 95% patient-bootstrap percentile intervals. Benchmark sample sizes can differ because invalid scores are excluded.', [40,90,45,50,65,65,65])
    tab(common_metrics, 'Table 2. Direct comparisons on stays with both valid benchmark scores.', [40,90,45,50,65,65,65])
    mb=metrics[(metrics['set']=='B') & (metrics.score=='Final model')].iloc[0]; mc=metrics[(metrics['set']=='C') & (metrics.score=='Final model')].iloc[0]
    tab(pd.DataFrame([['Set A nested CV', cv['mean'], cv['sd']], ['Set B', mb.auc, float('nan')], ['Set C', mc.auc, float('nan')]], columns=['Evaluation', 'AUROC', 'CV SD']), 'Table 3. Checkpoint 2 cross-validation compared with the independent evaluations; SD is across CV folds only.', [190,100,100])
    para(f'The CV estimate does not appear to be optimistic because the set-A nested-CV mean AUROC ({cv["mean"]:.3f}) was lower than the AUROCs on both set B with {mb.auc:.3f} and set C with {mc.auc:.3f}.')
    para(f'The set-A nested-CV standard deviation (SD) was {cv["sd"]:.3f}.')
    lower = f'{diff_ci[0]:.3f}'.replace('-', '−')
    upper = f'{diff_ci[1]:.3f}'.replace('-', '−')
    para(f'Set C had a slightly higher AUROC, but the difference could caused by chance since the 95% bootstrap confidence interval [{lower}, {upper}] includes zero.')
    para('My model had higher AUROCs than both SAPS-I and SOFA on sets B and C in Table 2. And this indicates that my model was better at distinguishing between patients who survived and those who died.')
    para(f'Because only {100*b_summary.prevalence:.1f}% of patients in set B died, the precision-recall curve is useful for evaluating model performance (shown in Figure 1). The average precision - {ap:.3f} was much higher than the baseline which is {b_summary.prevalence:.3f}, which means that the model performed well above random ranking.')
    fig('precision_recall.png', f'Figure 1. Set B precision-recall curve; average precision is {ap:.3f}, and the dashed line is the death prevalence. Precision-recall analysis highlights the fraction of alerts that are true deaths when deaths are a minority.')
    heading('3.3 Calibration')
    para('Table 4 summarizes calibration and overall probability accuracy; Figures 2 and 3 show locally weighted scatterplot smoothing (LOWESS) curves and the distribution of predicted risks.')
    tab(cal, 'Table 4. Calibration-in-the-large (ideal 0), calibration slope (ideal 1), Brier score and scaled Brier score.', [35,38,45,60,65,45,52,68])
    for name in 'bc':
        row=cal[cal['set']==name.upper()].iloc[0]
        intercept = f'{row.intercept:.3f}'.replace('-', '−')
        if name == 'b':
            para(f'For set B, the intercept of {intercept} suggests slight overprediction overall. Both the intercept and slope which is {row.slope:.3f} were close to their ideal values, indicating good overall calibration')
        else:
            para(f'For set C, the intercept which is {intercept} suggests slight underprediction, but both the intercept and slope which is {row.slope:.3f} were close to their ideal values, indicating good overall calibration.')
        fig(f'calibration_{name}.png', f'Figure {2 if name=="b" else 3}. Set {name.upper()} LOWESS calibration curve (span 0.40, no robust iterations for binary outcomes), pointwise 95% patient-bootstrap bands and histogram. The diagonal is ideal; sparse tails are uncertain.')
    para('The Brier score measures the mean squared difference between predicted probabilities and actual outcomes. Lower values indicating better performance. The scaled Brier scores show improvement over the baseline in both sets, because both were larger than 0')
    para('Figures 2 and 3 show generally good calibration. Set B slightly underpredicts risk around 0.30–0.40 and overpredicts around 0.70–0.80. Set C shows underprediction around 0.20–0.40 and overprediction around 0.56–0.80. However, the estimates at higher risks are less reliable because fewer patients fall within this range.')
    heading('3.4 Clinical usefulness')
    para('Sensitivity measures the proportion of patients who died that were correctly identified as high-risk, while positive predictive value measures the proportion of patients identified as high-risk who actually died.')
    para(f'A mortality risk threshold of {THRESHOLD:.0%} was used to identify patients for further clinical review. In set B, sensitivity was {sens:.3f} and PPV was {ppv:.3f}. {flagged:.1f} out of every 100 ICU stays identified as high-risk. The Challenge Event 1 score was {min(sens,ppv):.3f}, since PPV was lower than sensitivity.')
    fig('decision_curve.png', f'Figure 4. Net benefit on the {len(dca)} set B stays with valid SOFA, over thresholds 0.01-0.50. SOFA was converted to risk by logistic regression fitted on set A only. Comparisons use the same complete-score sample; treat-all and treat-none are references.')
    dy = dca['In-hospital_death'].to_numpy()
    nb_model = net_benefit(dy, dca.risk.to_numpy() >= THRESHOLD, THRESHOLD)
    nb_sofa = net_benefit(dy, dca.sofa_risk.to_numpy() >= THRESHOLD, THRESHOLD)
    nb_all = net_benefit(dy, np.ones(len(dy), dtype=bool), THRESHOLD)
    nb_all_text = f'{nb_all:.3f}'.replace('-', '−')
    para(f'At the {THRESHOLD:.0%} threshold, my model had a net benefit of {nb_model:.3f}, {nb_sofa:.3f} for SOFA, {nb_all_text} for treating all, and 0 for treating none. This shows that my model may be a better tool for identifying patients who need further clinical review.')
    para('As shown in Figure 4, my model has a higher net benefit than the other strategies over a wide range of thresholds. A higher threshold means fewer clinical reviews. However, more patients at risk of death may be missed. So, further evaluation is needed before clinical use.')
    heading('3.5 Subgroups')
    tab(subgroup, 'Table 5. Set B subgroup size, deaths, AUROC and calibration-in-the-large. Age uses a prespecified 65-year cutpoint.', [65,95,40,55,75,95])
    younger = subgroup[(subgroup.Group == 'Age') & (subgroup.Level == '<65')].iloc[0]
    older = subgroup[(subgroup.Group == 'Age') & (subgroup.Level == '65+')].iloc[0]
    male = subgroup[(subgroup.Group == 'Sex') & (subgroup.Level == 'Male')].iloc[0]
    female = subgroup[(subgroup.Group == 'Sex') & (subgroup.Level == 'Female')].iloc[0]
    surgical = subgroup[(subgroup.Group == 'ICU type') & (subgroup.Level == 'Surgical')].iloc[0]
    medical = subgroup[(subgroup.Group == 'ICU type') & (subgroup.Level == 'Medical')].iloc[0]
    cardiac = subgroup[(subgroup.Group == 'ICU type') & (subgroup.Level == 'Cardiac surgery')].iloc[0]
    para(f'The model performed better in patients under 65 which had AUROC = {younger.AUROC:.3f} than in patients aged 65 or older which had AUROC = {older.AUROC:.3f}. The negative calibration intercept in the younger group which had {younger["Cal. intercept"]:.3f} shows overall overprediction.')
    para(f"The model had similar AUROCs for male which was {male.AUROC:.3f} and female which was {female.AUROC:.3f}. However, it slightly underestimated mortality risk in males and overestimated risk in females since male's intercept is positive and female's intercept is negative.")
    para(f'The surgical ICU group had the highest AUROC = {surgical.AUROC:.3f}, while the medical ICU group had the lowest AUROC = {medical.AUROC:.3f}. The model also showed overprediction in the cardiac surgery group, with a intercept of {cardiac["Cal. intercept"]:.3f}. However, only {int(cardiac.Deaths)} patients died in this cardiac surgery group, so the estimate is more uncertain.')
    para('Some subgroups had fewer patients or deaths, so their estimates are less precise and more uncertain. The observed differences may also be due to chance.')
    heading('3.6 Interpretation')
    para('In Table 6, GCS is Glasgow Coma Scale, HCO3 is bicarbonate, HCT is hematocrit, BUN is blood urea nitrogen, and NIDiasABP is noninvasive diastolic arterial blood pressure. MechVent indicates recorded mechanical ventilation; RespRate is respiratory rate. pH measures acidity. The labels first, last, mean and count describe the corresponding measurement summary.')
    tab(coef.head(15), 'Table 6. Largest absolute standardized coefficients from the fitted ridge model. Signs describe conditional log-odds associations.', [300,100])
    para('The coefficients show associations, not causation. For example, HCT_count has a negative coefficient −0.131, suggesting that more frequent HCT counts are associated with lower predicted mortality risk. However, this does not mean that measuring HCT more often reduces mortality risk in real world.')
    para('Table 6 shows that GCS_last had the largest negative coefficient −0.450, while age had the largest positive coefficient 0.322. A higher last GCS score was associated with lower predicted mortality risk. Older age was associated with higher risk. The negative coefficient for recorded mechanical ventilation does not mean that ventilation reduces mortality, because the mortality may also influenced by treatment ways, etc.')
    heading('3.7 Most confident mistakes')
    para('In the case summaries, WBC means white blood cell count, Mg means magnesium and K means potassium.')
    para('Table 7 identifies the ten extreme-outcome cases and their largest signed contributions; the following paragraphs examine their observed measurements and limitations.')
    tab(cases.drop(columns='Assessment'), 'Table 7. Five highest-risk survivors and five lowest-risk deaths in set B. Contributions are standardized feature value times coefficient relative to the model reference; they are not causal explanations.', [55,50,35,55,273])
    for _, case in cases.iterrows():
        para(f'Record {case.RecordID} ({case.Outcome.lower()}, predicted risk {case.Risk:.3f}): the largest contributions were {case["Largest signed contributions"]}. The record has {case["Missing indicators"]} active missingness indicators. Assessment: {case.Assessment}')
    para("The feature contributions help explain the model's predictions, but they don't tell us why patients survived or died. These errors may be related to unusual values, missing data or limitations of the model. But we cannot confirm the exact reasons or whether the unusual values are actual data errors.")
    heading('3.8 Written conclusions')
    para(f'I think the model could help identify high-risk patients, but I do not recommend using it in the clinical practice now. The AUROCs were {mb.auc:.3f} on set B and {mc.auc:.3f} on set C, and calibration was overall good, because the calibration intersepts were close to 0, and the slopes were close to 1. At the {THRESHOLD:.0%} threshold, about {flagged:.0f} out of 100 patients would be identified as high-risk. The net benefit was {nb_model:.3f} in patients with available SOFA scores. However, more research is needed to see if the model can improve patient outcomes.')
    para('I think one limitation is that the data come from a single source, and we only have data from the first 48 hours in the ICU, so what happends after that we do not know. Some clinical information is also missing, also, this model may not perform well in other hospitals.')
    para('To avoid data leakage, I used the model and preprocessing fitted on set A only. I excluded patient ID, outcomes and data after 48 hours. I also checked record alignment and used only set A for the SOFA risk conversion.')
    para('The coefficients show associations but not causal effects. For example, HCT_count had a negative coefficient -0.131, but this does not mean that measuring HCT more often reduces mortality in the real world. The same applies to other monitoring and treatment variables.')
    SimpleDocTemplate('output/checkpoint3.pdf', pagesize=(612,792), leftMargin=65, rightMargin=65, topMargin=48, bottomMargin=48,
                      title='BIOSTAT 707 - Checkpoint 3', author='Wenqing Zhao').build(story)
    (OUT/'checkpoint3_report.md').write_text('\n'.join(text), encoding='utf-8')

