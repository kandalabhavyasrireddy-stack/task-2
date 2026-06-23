import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os



df = pd.read_excel(
    "ApexPlanet_DataAnalytics_Dataset.xlsx",
    engine="openpyxl"
)

print("Dataset Loaded Successfully")
print(df.head())


os.makedirs("outputs", exist_ok=True)



df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
    .str.lower()
)

# Remove duplicates
df = df.drop_duplicates()

# Missing values

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include="object").columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])



df.to_csv(
    "outputs/cleaned_dataset.csv",
    index=False
)



data_dictionary = pd.DataFrame({
    "Column_Name": df.columns,
    "Data_Type": df.dtypes.astype(str),
    "Missing_Values": df.isnull().sum().values,
    "Unique_Values": df.nunique().values
})

data_dictionary.to_csv(
    "outputs/data_dictionary.csv",
    index=False
)



num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include="object").columns



if len(num_cols) > 0:

    plt.figure(figsize=(8,5))

    df[num_cols[0]].hist(bins=20)

    plt.title(f"Distribution of {num_cols[0]}")
    plt.xlabel(num_cols[0])
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        "outputs/01_histogram.png"
    )

    plt.show()



if len(cat_cols) > 0:

    plt.figure(figsize=(10,5))

    df[cat_cols[0]].value_counts().head(10).plot(
        kind='bar'
    )

    plt.title(f"Top Categories - {cat_cols[0]}")
    plt.xlabel(cat_cols[0])
    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        "outputs/02_bar_chart.png"
    )

    plt.show()


if len(cat_cols) > 0:

    plt.figure(figsize=(8,8))

    df[cat_cols[0]].value_counts().head(5).plot(
        kind='pie',
        autopct='%1.1f%%'
    )

    plt.ylabel("")

    plt.title(
        f"{cat_cols[0]} Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/03_pie_chart.png"
    )

    plt.show()



if len(num_cols) >= 2:

    plt.figure(figsize=(8,5))

    plt.scatter(
        df[num_cols[0]],
        df[num_cols[1]]
    )

    plt.xlabel(num_cols[0])
    plt.ylabel(num_cols[1])

    plt.title(
        f"{num_cols[0]} vs {num_cols[1]}"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/04_scatter_plot.png"
    )

    plt.show()



if len(num_cols) >= 2:

    corr = df[num_cols].corr()

    plt.figure(figsize=(10,8))

    plt.imshow(corr)

    plt.colorbar()

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        "outputs/05_heatmap.png"
    )

    plt.show()



if len(num_cols) > 0:

    plt.figure(figsize=(8,5))

    plt.boxplot(
        df[num_cols[0]].dropna()
    )

    plt.title(
        f"Box Plot - {num_cols[0]}"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/06_boxplot.png"
    )

    plt.show()


summary = df.describe()

summary.to_csv(
    "outputs/summary_report.csv"
)

print("\nTask Completed Successfully")
print("Check outputs folder.")


