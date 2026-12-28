# Can AI Predict a Product Return?

A classification project that predicts whether a customer will return a product or keep it.

## Problem
Product returns cost businesses money. This model uses customer and product signals to flag high return risk before it happens.

## Features
| Feature | Meaning | Training Range |
|---|---|---|
| Price_k | Product price in thousands | 5 - 70 |
| Delivery_Days | Days delivery took | 1 - 9 |
| Rating | Product rating given | 1 - 5 |
| Previous_Returns | How many products customer returned before | 0 - 5 |

## Target
- `Returned = 1` : Customer returned the product
- `Returned = 0` : Customer kept the product

## Model
- Algorithm: XGBoost Classifier (`XGBClassifier`)
- Train/test split: 70% train, 30% test
- `random_state=42` for reproducibility
- `stratify=y` so both classes appear fairly in train and test

## Metrics
This is classification, so we do not use MAE or RMSE. We use:
- **Accuracy**: Overall correct predictions
- **Precision**: Of products flagged as return risk, how many truly returned
- **Recall**: Of products truly returned, how many we caught
- **F1 Score**: Balance between Precision and Recall

Metrics are calculated on the test set and displayed in the app.

