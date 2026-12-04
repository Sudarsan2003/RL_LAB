# KIMORE cleaning report

- Usable subject-exercise pairs: **380 of 390**, from 77 subjects
- Frames with a second tracked body resolved: 147 in 3 recordings
- Off-body and unstable frames dropped: 947 in 13 recordings
- Recordings still containing tracking jumps: 2
- Exercises with more than one distinct take: 9
- Usable recordings with depth video: 259; with RGB video: 0
- Median blank lines per recording: 3.7%; median joints fully tracked: 96.1%
- Split: {'train': 55, 'test': 11, 'val': 11}

## Excluded

- B_ID8 Es4: no_position_data;no_clinical_score
- E_ID17 Es1: no_clinical_score
- E_ID17 Es2: no_clinical_score
- E_ID17 Es3: no_clinical_score
- E_ID17 Es4: no_clinical_score
- E_ID17 Es5: no_clinical_score
- E_ID8 Es2: no_position_data;no_clinical_score
- NE_ID11 Es5: no_position_data
- NE_ID24 Es2: no_position_data
- S_ID5 Es3: no_position_data

## Recordings with gaps over 0.5 s

- NE_ID6 Es3: 1.0 gap(s), longest 1.467 s
- P_ID5 Es1: 1.0 gap(s), longest 12.333 s
- S_ID2 Es5: 1.0 gap(s), longest 0.633 s

## Label issues handled

- E_ID1: CG/Expert/E_ID1/Es3/Label/SuppInfo_E_ID1.xlsx has group CG_E; used folder
- E_ID1: CG/Expert/E_ID1/Es4/Label/SuppInfo_E_ID1.xlsx has group CG_E; used folder
- E_ID1: CG/Expert/E_ID1/Es5/Label/SuppInfo_E_ID1.xlsx has group CG_E; used folder
- E_ID16: CG/Expert/E_ID16/Es2/Label/ClinicalAssessment_E_ID16.xlsx says ID E_ID17; used folder ID
- NE_ID2: CG/NotExpert/NE_ID2/Es1/Label/ClinicalAssessment_NE_ID2.xlsx says ID E_ID1; used folder ID
- NE_ID2: CG/NotExpert/NE_ID2/Es2/Label/ClinicalAssessment_NE_ID2.xlsx says ID E_ID1; used folder ID
- NE_ID2: CG/NotExpert/NE_ID2/Es3/Label/ClinicalAssessment_NE_ID2.xlsx says ID E_ID1; used folder ID
- NE_ID2: CG/NotExpert/NE_ID2/Es4/Label/ClinicalAssessment_NE_ID2.xlsx says ID E_ID1; used folder ID
- NE_ID2: CG/NotExpert/NE_ID2/Es5/Label/ClinicalAssessment_NE_ID2.xlsx says ID E_ID1; used folder ID
