# Could you have diabetes and not know it?

**A calibrated risk model for undiagnosed diabetes, tested against the quiz doctors already use.** [Take the quiz](https://kush3360-ui-undiagnosed-diabetes-risk-appstreamlit-app-a8wmys.streamlit.app/)

About 1 in 20 US adults who have never been told they have diabetes meet the blood-test cutoff for it. I trained a model on simple quiz answers from the CDC's NHANES survey (2007–2016), then tested it once on people surveyed later (2017–March 2020).

**Main finding: the seven-question ADA quiz is hard to beat.** My model ranks people about as well as the quiz, and the small gain is within the margin of error. What it adds is an honest percentage: when it says 5% risk, about 5% of those people have undiagnosed diabetes.

| Main test, 2017–March 2020 (3,088 adults, 201 cases) | ADA quiz | This model |
|---|---|---|
| Ranking (AUC, 95% interval) | 0.780 (0.736 to 0.819) | 0.801 (0.759 to 0.842) |
| Cases caught, same number of blood tests | 81% | 82% |
| Blood tests per case found, same number of tests | 10.5 | 10.3 |
| Gives a calibrated probability | No | Yes (observed/expected 0.98, slope 0.97) |

The AUC gain is +0.021, with a 95% interval of -0.006 to +0.052. Because that includes zero, I do not claim the model beats the quiz.

![Model against quiz](reports/figures/01_model_vs_quiz.png)
![Calibration](reports/figures/02_calibration.png)

![The quiz app](docs/app.png)

## Does it work equally well for everyone?

No, and this is the main limit on using it.

- **Asian adults:** both tools catch only about half of cases (quiz 44%, model 51%; 30 cases). The model's average estimate for this group is about half the true rate. The app says so.
- **Adults under 40:** the model caught 79% of cases and the quiz 27%. That rests on 24 cases, and the model also flags twice as many people in this age group (15% against 8%).
- **Ages 40 to 59:** the quiz did slightly better (77% against 72%).
- **Hispanic adults:** the model caught 85% and the quiz 62%, while flagging 44% against 31% (50 cases).

Race is used only for this check. It is not an input to the model.

![Results by group](reports/figures/03_groups.png)

## How it works

1. **Data:** 91 files downloaded from the CDC, with a checksum for each in `data/manifest.json`. DuckDB SQL (`sql/features.sql`) joins them into one row per adult.
2. **Who is included:** adults 20 and older, never told they have diabetes, not on diabetes medicine, not pregnant, with both an A1C and a fasting glucose result. That is 15,759 people, 961 of them with undiagnosed diabetes.
3. **Outcome:** A1C of 6.5% or higher, or fasting glucose of 126 mg/dL or higher.
4. **Inputs:** only answers a person can give at home. Height and weight are self-reported, because that is what a quiz taker types in. Blood results are never inputs.
5. **Model choice:** eight candidates, from logistic regression to LightGBM, compared by cross-validation on 2007–2016 only. The winner is a small LightGBM model in which risk can only rise with age and BMI.
6. **Fair statistics:** every number uses the survey weights. Intervals resample whole survey areas, because neighbours resemble each other.

## Other checks

- **2021–2023 survey** (2,485 adults, 136 cases): AUC 0.779 for the model and 0.775 for the quiz. This is a weaker test because the CDC dropped the family history and gestational diabetes questions and changed the activity question.
- **A1C-only definition**, which allows a larger sample (6,644 adults, 237 cases): AUC 0.794 against 0.774, gain -0.004 to +0.042. Same conclusion.

## Limits

- One round of blood tests is not a diagnosis. Doctors usually confirm with a second result.
- The quiz is scored from survey answers, not from people filling in the paper form.
- This is a student project, not medical advice.

## Run it

```bash
pip install -r requirements.txt
make app      # the quiz, using the saved model
make test
make all      # download the data again and retrain
```

Data: Centers for Disease Control and Prevention, National Center for Health Statistics, [National Health and Nutrition Examination Survey](https://wwwn.cdc.gov/nchs/nhanes/). The CDC does not endorse this project. Quiz: [ADA type 2 diabetes risk test](https://professional.diabetes.org/sites/dpro/files/2023-12/type_2_diabetes_risk_test.pdf), developed by [Bang et al., 2009](https://pubmed.ncbi.nlm.nih.gov/19949143/).
