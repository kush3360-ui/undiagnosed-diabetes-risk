-- One row per adult with quiz answers, blood results and survey weights.
-- raw_<table> views hold every cycle stacked, with columns missing in a cycle left null.
-- NHANES codes: 1 yes, 2 no, 7/9 (or 77/99, 7777/9999) refused / don't know, which become null.
CREATE OR REPLACE TABLE adults AS
WITH joined AS (
    SELECT
        d.cycle, d.seqn,
        d.sdmvstra AS stratum, d.sdmvpsu AS psu,
        COALESCE(g.wtsafprp, g.wtsaf2yr) AS w_fasting,
        COALESCE(h.wtph2yr, d.wtmecprp, d.wtmec2yr) AS w_exam,
        d.ridageyr AS age,
        CASE d.riagendr WHEN 1 THEN 1 WHEN 2 THEN 0 END AS male,
        CASE WHEN d.ridreth3 = 6 THEN 'Asian'
             WHEN d.ridreth1 IN (1, 2) THEN 'Hispanic'
             WHEN d.ridreth1 = 3 THEN 'White'
             WHEN d.ridreth1 = 4 THEN 'Black'
             ELSE 'Other' END AS race,
        d.ridexprg = 1 AS pregnant,
        q.diq010 AS told_diabetes, q.diq050 AS insulin, q.diq070 AS pills,
        h.lbxgh AS a1c,
        CASE WHEN COALESCE(g.wtsafprp, g.wtsaf2yr) > 0 THEN g.lbxglu END AS fpg,
        b.bmxbmi AS bmi_measured,
        -- People taking an online quiz type in their own height and weight,
        -- so the model uses self-reported values too.
        CASE WHEN w.whd010 BETWEEN 48 AND 84 AND w.whd020 BETWEEN 70 AND 600
             THEN 703.0 * w.whd020 / (w.whd010 * w.whd010) END AS bmi,
        CASE p.bpq020 WHEN 1 THEN 1 WHEN 2 THEN 0 END AS hypertension,
        -- 2007-2010 skipped this question for people whose cholesterol was never
        -- checked (bpq060 = 2). They were never told it was high, so that is a "no".
        CASE WHEN p.bpq080 = 1 THEN 1 WHEN p.bpq080 = 2 OR p.bpq060 = 2 THEN 0 END AS high_cholesterol,
        CASE m.mcq300c WHEN 1 THEN 1 WHEN 2 THEN 0 END AS family_history,
        r.rhq162 AS rhq162,
        CASE WHEN d.cycle = '2021-2023' THEN
                 CASE WHEN a.pad790q BETWEEN 1 AND 7000 OR a.pad810q BETWEEN 1 AND 7000 THEN 1
                      WHEN a.pad790q = 0 AND a.pad810q = 0 THEN 0 END
             ELSE
                 CASE WHEN a.paq650 = 1 OR a.paq665 = 1 THEN 1
                      WHEN a.paq650 = 2 AND a.paq665 = 2 THEN 0 END
        END AS active,
        CASE s.smq020 WHEN 1 THEN 1 WHEN 2 THEN 0 END AS ever_smoked,
        CASE WHEN COALESCE(sl.sld012, sl.sld010h) <= 24 THEN COALESCE(sl.sld012, sl.sld010h) END AS sleep_hours,
        CASE WHEN u.huq010 BETWEEN 1 AND 5 THEN u.huq010 END AS general_health
    FROM raw_demo d
    LEFT JOIN raw_diq q USING (cycle, seqn)
    LEFT JOIN raw_ghb h USING (cycle, seqn)
    LEFT JOIN raw_glu g USING (cycle, seqn)
    LEFT JOIN raw_bmx b USING (cycle, seqn)
    LEFT JOIN raw_whq w USING (cycle, seqn)
    LEFT JOIN raw_bpq p USING (cycle, seqn)
    LEFT JOIN raw_mcq m USING (cycle, seqn)
    LEFT JOIN raw_rhq r USING (cycle, seqn)
    LEFT JOIN raw_paq a USING (cycle, seqn)
    LEFT JOIN raw_slq sl USING (cycle, seqn)
    LEFT JOIN raw_smq s USING (cycle, seqn)
    LEFT JOIN raw_huq u USING (cycle, seqn)
    WHERE d.ridageyr >= 20
)
SELECT
    * EXCLUDE (rhq162),
    -- Men and women who were never pregnant were not asked, which counts as "no".
    -- The question does not exist in 2021-2023, so it stays unknown for women there.
    CASE WHEN male = 1 THEN 0
         WHEN cycle = '2021-2023' THEN NULL
         WHEN rhq162 = 1 THEN 1
         WHEN rhq162 IN (7, 9) THEN NULL
         ELSE 0 END AS gestational,
    -- "Never told": answered no or borderline, and takes no diabetes medicine.
    told_diabetes IN (2, 3) AND COALESCE(insulin, 2) <> 1 AND COALESCE(pills, 2) <> 1 AS undiagnosed_pool
FROM joined;
