# Customer Segmentation & Anomaly Detection

An end-to-end unsupervised machine learning project that analyzes real-world retail transaction data to identify customer segments, understand purchasing behavior, and detect unusual customer patterns using RFM analysis, K-Means clustering, DBSCAN, and Isolation Forest.

\<p align="center">   \<a href="[https://customersegmentation-ddd8utwnyuje6g67jzd7jg.streamlit.app/](https://customersegmentation-ddd8utwnyuje6g67jzd7jg.streamlit.app/)">     \<strong>🚀 Live Dashboard\</strong>   \</a>   \&nbsp; | \&nbsp;   \<a href="[https://github.com/kishoricharpe9-ai/CustomerSegmentation](https://github.com/kishoricharpe9-ai/CustomerSegmentation)">     \<strong>GitHub Repository\</strong>   \</a> \</p>

---

## Project Overview

Understanding customer purchasing behavior is essential for businesses to improve customer retention, identify valuable customer groups, and make informed marketing decisions.

This project explores how unsupervised machine learning can transform raw retail transaction records into meaningful customer-level insights.

Using historical transaction data from a real UK-based online retailer, the project builds an RFM-based customer segmentation pipeline, explores different clustering approaches, and applies anomaly detection to identify customers with unusual purchasing patterns.

The results are presented through an interactive Streamlit dashboard that allows users to explore customer segments, analyze anomalies, look up individual customers, and build targeted customer lists.

## Dataset: Real-World UK Online Retail Transactions

**This project uses the Online Retail dataset from the UCI Machine Learning Repository.**

Unlike synthetic datasets commonly used in introductory machine learning projects, this dataset contains actual historical transactions from a UK-based and registered non-store online retail business.

The dataset covers transactions between **December 1, 2010 and December 9, 2011**, providing a real-world view of customer purchasing behavior over approximately one year.

The retailer primarily sells unique all-occasion gift products, and many of its customers are wholesalers. This makes the dataset particularly interesting for studying differences between occasional buyers, frequent customers, and high-spending purchasing patterns.

### Dataset Highlights

| Attribute          | Details                             |
| ------------------ | ----------------------------------- |
| Source             | UCI Machine Learning Repository     |
| Business Domain    | Online Retail / E-commerce          |
| Business Location  | United Kingdom                      |
| Data Type          | Real historical transaction records |
| Total Transactions | 541,909                             |
| Time Period        | December 2010 – December 2011       |
| Product Category   | All-occasion gifts                  |
| Customer Base      | Retail customers and wholesalers    |
| Original File      | Online_retail.xlsx                  |
| Currency           | British Pound Sterling (GBP)        |

**Dataset Source:** [UCI Machine Learning Repository – Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)

### Dataset Features

The original transaction-level dataset contains the following fields:

| Feature     | Description                                                                                          |
| ----------- | ---------------------------------------------------------------------------------------------------- |
| InvoiceNo   | Unique invoice number assigned to each transaction. Entries beginning with C indicate cancellations. |
| StockCode   | Unique product code.                                                                                 |
| Description | Product name or description.                                                                         |
| Quantity    | Number of items purchased.                                                                           |
| InvoiceDate | Date and time of the transaction.                                                                    |
| UnitPrice   | Price per unit in GBP.                                                                               |
| CustomerID  | Unique customer identifier.                                                                          |
| Country     | Country where the customer resides.                                                                  |

The dataset contains transactions from a UK-registered retailer, but its customers are not limited to the UK. The Country field captures the international customer base.

*The dataset is distributed by UCI for research and educational use under the Creative Commons Attribution 4.0 license.*

---

## Machine Learning Workflow

### 1. Data Cleaning and Exploratory Data Analysis

- Inspected the original transaction-level data.
- Examined missing customer identifiers and incomplete records.
- Investigated cancelled transactions and negative quantities.
- Explored customer purchasing patterns, transaction distributions, and monetary values.
- Prepared the data for customer-level analysis.

### 2. RFM Feature Engineering

Converted transaction-level records into customer-level behavioral features using RFM analysis.

| Metric    | Description                                               |
| --------- | --------------------------------------------------------- |
| Recency   | Number of days since the customer's most recent purchase. |
| Frequency | Number of purchases made by the customer.                 |
| Monetary  | Total monetary value of purchases made by the customer.   |

These metrics provide a structured representation of customer engagement and purchasing behavior.

### 3. Data Transformation and Scaling

- Applied feature transformations to handle skewed distributions.
- Scaled RFM features before clustering.
- Prepared customer-level data for unsupervised learning.

### 4. Customer Segmentation using K-Means

Applied K-Means clustering to group customers based on their RFM characteristics.

- Explored different cluster configurations.
- Used the Elbow Method and Silhouette Score to support cluster selection.
- Analyzed the resulting customer groups based on their purchasing behavior.

### 5. Density-Based Clustering using DBSCAN

Explored DBSCAN as an alternative clustering technique.

Unlike K-Means, DBSCAN identifies groups based on data density and can classify observations that do not belong to dense regions as noise.

This provides a different perspective on customer grouping and unusual observations.

### 6. Anomaly Detection using Isolation Forest

Applied Isolation Forest to identify customers with unusual combinations of Recency, Frequency, and Monetary values.

The model assigns:

- **1:** Not flagged as an outlier.
- **-1:** Flagged as an outlier.

Flagged customers are retained for further investigation rather than automatically removed. An unusual purchasing pattern does not necessarily indicate a low-value or undesirable customer.

---

## Interactive Streamlit Dashboard

The project includes an interactive dashboard built with Streamlit and Plotly.

[**Open the Live Customer Segmentation Dashboard**](https://customersegmentation-ddd8utwnyuje6g67jzd7jg.streamlit.app/)

### Dashboard Features

**1. Segment Overview**

- Customer distribution across segments.
- Revenue contribution by customer segment.
- Recency versus Monetary analysis.
- Interactive customer-level visualizations.

**2. Outlier Breakdown**

- Distribution of flagged and non-flagged customers.
- Anomaly comparison across customer segments.
- Customer-level RFM profile analysis.

**3. Customer Target Builder**

- Filter customers using Recency and Monetary thresholds.
- Identify customers matching selected criteria.
- View their purchasing metrics and segment assignments.
- Export selected customer records as CSV.

**4. Customer Lookup**

- Search for individual customers using Customer ID.
- View their assigned segment.
- Inspect Recency, Frequency, and Monetary metrics.
- Check whether their purchasing behavior was flagged by Isolation Forest.

---

## Technology Stack

| Category             | Tools                       |
| -------------------- | --------------------------- |
| Programming Language | Python                      |
| Data Processing      | Pandas, NumPy               |
| Data Visualization   | Matplotlib, Seaborn, Plotly |
| Machine Learning     | Scikit-learn                |
| Clustering           | K-Means, DBSCAN             |
| Anomaly Detection    | Isolation Forest            |
| Dashboard            | Streamlit                   |
| Dataset Format       | Excel (.xlsx), CSV          |

## Project Structure

```text
CustomerSegmentation/
│
├── app.py
├── rfm_seg.csv
├── Online_retail.xlsx
├── requirements.txt
├── README.md
└── notebooks/
    └── Customer_Segmentation.ipynb
```

*The structure above is illustrative; adjust it to match the files actually committed to the repository.*

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/kishoricharpe9-ai/CustomerSegmentation.git

cd CustomerSegmentation
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard will be available at:

```text
http://localhost:8501
```

**Note:** The dashboard loads the processed customer-level dataset (`rfm_seg.csv`). The original Excel dataset and analysis notebook are used for the data preparation and machine learning workflow.

---

## Key Learnings

- Translating raw transactional data into meaningful customer-level features.
- Applying RFM analysis to understand customer purchasing behavior.
- Exploring and comparing unsupervised clustering approaches.
- Using Isolation Forest for anomaly detection.
- Interpreting customer segments through behavioral metrics.
- Building interactive data applications using Streamlit and Plotly.
- Connecting machine learning outputs to practical business analysis.

## Limitations

- The analysis is based on historical transactions from 2010–2011 and may not represent current retail behavior.
- Customer segments depend on the selected RFM features, preprocessing choices, and clustering configuration.
- Isolation Forest identifies statistically unusual patterns, not necessarily fraudulent or undesirable customers.
- Customer targeting is rule-based and does not predict churn or future purchases.
- The deployed dashboard uses preprocessed data rather than a live CRM or transaction database.

## Future Improvements

- Add automated preprocessing for new transaction datasets.
- Explore additional customer behavior and lifetime value metrics.
- Compare alternative clustering and anomaly detection methods.
- Introduce predictive customer churn modeling.
- Integrate the dashboard with a database for regularly updated customer insights.

---

## References

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.

[https://doi.org/10.24432/C5BW33](https://doi.org/10.24432/C5BW33)

**Dataset License:** Creative Commons Attribution 4.0 International (CC BY 4.0).

---

**Developed by [Kishori Charpe](https://github.com/kishoricharpe9-ai)**
