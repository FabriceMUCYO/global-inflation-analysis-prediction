# Data Dictionary
## Dataset Source

**Indicator Code:** `FP.CPI.TOTL.ZG`

**Indicator Name:** *Inflation, consumer prices (annual %)*

---

## Dataset Description

The dataset contains annual inflation rates for countries and regions collected from the World Bank API. After extraction, the data is cleaned and stored in PostgreSQL for analysis, machine learning, Tableau visualization and AI-assisted querying.

---

| Column Name | Data Type | Description |
|-------------|-----------|-------------|
| `indicator_code` | Text | World Bank indicator code. |
| `indicator_name` | Text | Name of the inflation indicator. |
| `country_code` | Text | Three-letter ISO country code. |
| `country_name` | Text | Name of the country or region. |
| `year` | Integer | Year when the inflation rate was recorded. |
| `inflation_rate` | Decimal | Annual inflation rate expressed as a percentage. |

---
