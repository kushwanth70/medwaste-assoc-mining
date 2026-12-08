# Data Sources and Calibration References

> **CRITICAL DISCLAIMER:** All transaction data in this repository is **SIMULATED** synthetically for academic exploration in Unsupervised Learning. No real hospital or patient records were accessed or compromised.

## Statutory & Regulatory Framework

1. **Bio-Medical Waste Management Rules, 2016 (BMWM 2016)**
   *Ministry of Environment, Forest and Climate Change (MoEF&CC), Government of India.*
   Notification G.S.R. 343(E), published in the Gazette of India.
   - Schedule I: Categorisation and Colour-coding of Bio-medical Waste (Yellow, Red, White, Blue).
   - Schedule II: Standards for Treatment and Disposal of Bio-medical Wastes.
   - Prescribes the mandatory baseline segregation standard across healthcare facilities in India.
   - URL: https://cpcb.nic.in/Bio-Medical-Waste.php

2. **Central Pollution Control Board (CPCB) Guidelines**
   *Central Pollution Control Board, Delhi, India.*
   - Annual Report on Implementation of Bio-Medical Waste Management Rules.
   - Guidelines for Handling of Bio-medical Waste Generated during Treatment/Diagnosis/Quarantine.
   - Provides empirical baseline estimates on total waste generation rates (~1.5–2.0 kg/bed/day in tertiary facilities, ~15–20% hazardous component).

## World Health Organization (WHO) Benchmarks

3. **Safe management of wastes from health-care activities (2nd edition)**
   *Editors: Yves Chartier, Jorge Emmanuel, Ute Pieper, et al. World Health Organization (2014).*
   - ISBN: 978 92 4 154856 4.
   - Used for characterising waste streams by clinical area:
     - Operating Theatres (OT): high anatomical, blood-soiled dressing, sharp density.
     - Intensive Care Units (ICU): high IV tubing, catheter, syringe, disposable glove co-occurrence.
     - Oncology / Chemotherapy: cytotoxic pharmaceuticals, specialized protective wear.
     - Renal Dialysis: high-volume single-use tubing, filter cartridges, contaminated plastics.

## Peer-Reviewed Literature on Healthcare Waste Segregation

4. **Askarian, M., Heidarpoor, P., & Assadian, O. (2010)**
   *A total quality management approach to healthcare waste management in Namazi Hospital, Iran.*
   Waste Management, 30(11), 2321-2326.
   - Documented the frequent missegregation co-occurrence between packaging/paper and clinical sharps.

5. **Windfeld, E. S., & Brooks, M. S. L. (2015)**
   *Medical waste management - A review.*
   Journal of Environmental Management, 163, 98-108.
   - Review of segregation failures at generation points and justification for department-specific bin placement.

6. **Singh, B. P., Sharma, V., & Sharma, M. (2017)**
   *Assessment of biomedical waste generation and management practices in healthcare establishments.*
   Journal of Environmental Science and Pollution Research, 24(12), 11200-11215.
   - Empirical reference for Indian private and public hospital waste generation ratios.

## Synthetic Calibration Methodology

To ground our association rule mining without privacy infringement:
- **Marginal Probabilities:** Assigned per department based on the clinical procedures typical of that unit (e.g. `pathological_specimen` probability = 0.90 in Pathology, but only 0.05 in General Ward).
- **Correlation Injection:** Realistic procedure kits were injected as joint probabilities (e.g. `IV_tubing` + `syringe_no_needle` + `gloves` co-occurrence).
- **Ground Truth Hidden Patterns:** 5 targeted co-occurrence bundles (H1 through H5) were deliberately planted with elevated affinity multipliers (2.2× to 3.5×) to rigorously test whether unsupervised FP-Growth and Apriori algorithms reliably uncover them.
- **Noise Model:** 10% of transactions are generated via uniform random selection over all categories to represent human error, cross-contamination, and general housekeeping unpredictability.
