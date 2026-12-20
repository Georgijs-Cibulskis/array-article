from scipy.stats import wilcoxon

# Example paired data (same length!)
model_a = [1170.58,
849.12,
1996.32,
645.45,
705.69,
1946.53,
1305.35,
3275.40,
778.79,
2724.29

]
model_b = [545.2297,
524.9,
528.298,
579.896,
528.3571,
817.3851,
619.9126,
648.5851,
571.2031,
817.6031

]

# Perform Wilcoxon signed-rank test
stat, p_value = wilcoxon(model_a, model_b)

print(f"Statistic: {stat}")
print(f"P-value: {p_value}")

# Interpretation
alpha = 0.05
if p_value < alpha:
    print("Significant difference (reject H0)")
else:
    print("No significant difference (fail to reject H0)")