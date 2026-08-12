# EV Charging Time Prediction

**Predictive Modeling Project** — Linear Regression applied to real-world electric vehicle (EV) charging session data.

## Research Problem

Electric vehicle charging time depends on how much energy is delivered, but in real workplace charging settings it is also shaped by human behavior — how long people leave their car connected, time of day, and workplace norms. This project asks: **can we predict how long an EV charging session will last using session and behavioral features, with a simple Linear Regression model?**

## Dataset Source

**Electric Vehicle Charging Dataset** (workplace charging sessions)
- Original source: [A Field Experiment on Workplace Norms and Electric Vehicle Charging Etiquette](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/NFPQLW) — Harvard Dataverse, Prof. Omar Asensio, Georgia Tech School of Public Policy.
- Also available on Kaggle as *"Electric Vehicle Charging Dataset"*.
- **3,395 real charging sessions** from 85 EV drivers, 105 charging stations, and 25 workplace sites (manufacturing plants, offices, R&D centers).
- File used: `station_data_dataverse.csv`

### Key columns
| Column | Description |
|---|---|
| `kwhTotal` | Energy delivered in the session (kWh) |
| `chargeTimeHrs` | **Target** — duration of the charging session (hours) |
| `distance` | Distance from user's home to the charging site (miles) |
| `facilityType` | 1=manufacturing, 2=office, 3=R&D, 4=other |
| `managerVehicle` | 1 if the vehicle is typically used by a manager |
| `startTime` | Hour of day the session started (1–24) |
| `Mon`...`Sun` | Binary flags for day of week |

## Methodology

1. **Data Cleaning**
   - Removed 55 sessions with `kwhTotal = 0` (invalid/erroneous logs)
   - Removed sessions with `chargeTimeHrs > 24` (car left plugged in without active charging)
   - Imputed missing `distance` values (~31% missing) with the median
   - Final dataset: **3,339 sessions**

2. **Feature Selection**: `kwhTotal`, `distance`, `facilityType`, `managerVehicle`, `startTime`, and day-of-week flags (`Sun` dropped as baseline)

3. **Model**: `sklearn.linear_model.LinearRegression`, trained on an 80/20 train-test split (`random_state=42`)

4. **Evaluation Metrics**: MAE, RMSE, R² Score

## Results

| Metric | Value |
|---|---|
| MAE | 0.820 hours |
| RMSE | 1.111 hours |
| R² Score | 0.1811 |

**Summary:** Energy delivered (`kwhTotal`) is the strongest predictor of charging time, which matches physical intuition. However, the modest R² (~0.18) is an honest and expected result for this dataset — the source study specifically investigates *workplace charging etiquette*, meaning session duration is driven as much by human/organizational behavior (leaving a car plugged in after it's done charging) as by the actual energy transfer. A purely linear numeric model can only capture part of that variance.

### Visualizations

**1. Energy Delivered vs Charging Time (with regression line)**
![Scatter plot with regression line](plot1_scatter_regression.png)

**2. Actual vs Predicted Charging Time**
![Actual vs predicted](plot2_actual_vs_predicted.png)

**3. Correlation Heatmap**
![Correlation heatmap](plot3_correlation_heatmap.png)

## Repository Structure

```
├── README.md                          # This file
├── EV_Charging_Time_Prediction.ipynb  # Full analysis notebook (data cleaning, EDA, model, evaluation)
├── station_data_dataverse.csv         # Raw dataset
├── plot1_scatter_regression.png       # Visualization: regression scatter plot
├── plot2_actual_vs_predicted.png      # Visualization: actual vs predicted
└── plot3_correlation_heatmap.png      # Visualization: correlation heatmap
```

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook EV_Charging_Time_Prediction.ipynb
```

## Future Scope

- Try non-linear models (Random Forest, Gradient Boosting) to capture behavioral non-linearity
- Include `platform` (iOS/Android/web) and `stationId` as categorical features
- Model "active charging time" separately from "plugged-in time"
