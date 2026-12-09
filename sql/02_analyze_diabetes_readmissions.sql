-- Run after importing diabetic_data.csv. In pgAdmin, select and run each
-- numbered statement individually to view its own Data Output.

-- 1. Check the number of encounters and distinct patients.
SELECT COUNT(*) AS encounters,
       COUNT(DISTINCT encounter_id) AS unique_encounters,
       COUNT(DISTINCT patient_nbr) AS unique_patients
FROM public.diabetes_raw;

-- 2. Check the outcome labels.
SELECT readmitted, COUNT(*) AS encounters
FROM public.diabetes_raw
GROUP BY readmitted
ORDER BY readmitted;

-- 3. Calculate the observed 30-day readmission rate by prior inpatient stays.
-- Each row of the source is an encounter, not a distinct patient.
WITH cleaned AS (
    SELECT CAST(NULLIF(number_inpatient, '?') AS INTEGER) AS prior_inpatient,
           CASE WHEN readmitted = '<30' THEN 1 ELSE 0 END AS readmit_30d
    FROM public.diabetes_raw
    WHERE readmitted IN ('<30', '>30', 'NO')
), grouped AS (
    SELECT CASE
               WHEN prior_inpatient = 0 THEN '0'
               WHEN prior_inpatient = 1 THEN '1'
               ELSE '2+'
           END AS prior_stays,
           readmit_30d
    FROM cleaned
    WHERE prior_inpatient IS NOT NULL
)
SELECT prior_stays,
       COUNT(*) AS encounters,
       SUM(readmit_30d) AS readmissions_30d,
       ROUND(100.0 * SUM(readmit_30d) / COUNT(*), 2) AS rate_pct
FROM grouped
GROUP BY prior_stays
ORDER BY prior_stays;
