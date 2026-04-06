# FINDINGS - Student Performance Analysis

## 📊 Dataset Description
- **Final dataset shape**: (2000, 10) - 2000 students × 10 features
- **Data quality handling** (see output/data_profile.txt):
  - commute_minutes: ~10% missing → **filled with median**
  - study_hours_weekly: ~5% missing → **dropped rows** (minimal impact)
- **Result**: Clean dataset ready for modeling

## 📈 Distribution Findings

### Variable Distributions
| Variable | Distribution Shape | Key Observation | Chart Reference |
|----------|------------------|-----------------|-----------------|
| **GPA** | Right-skewed | Most students B+/A- range | gpa_distribution.png |
| **Study Hours** | Normal | 8-14 hours/week typical | study_hours_distribution.png|
| **Attendance** | Left-skewed | Most >85% attendance | attendance_distribution.png |

### Department GPA Differences
**See**: gpa_by_department.png 
**Insight**: Engineering outperforms by ~0.5 GPA points

## 🔗 Correlation Findings
**From**: correlation_heatmap.png

| Pair | Correlation (r) | Strength |
|------|----------------|----------|
| study_hours_weekly ↔ gpa | **0.639** |  STRONG |
| gpa ↔ attendance_pct | **0.041** | Very Weak |

**Visuals**:
- scatter_1_study_gpa.png
- scatter_2_attendance_gpa.png

**Explanation**: Study hours explain **~40% of GPA variance**. Attendance has minimal impact.  
**⚠️ Important**: Correlation ≠ causation

## 🧪 Hypothesis Test Results

### Test 1: "Internships → Higher GPA"



Challenge.py 

- A strong positive correlation (r=0.64) was found between study hours and GPA, indicating that increased study time is associated with better academic performance.

- Attendance showed almost no correlation with GPA (r=0.045), suggesting that attendance alone does not strongly influence grades.

- ANOVA results (p=0.82) indicate no significant difference in GPA across departments.

- Chi-square test (p=0.30) shows no significant relationship between department and scholarship status.