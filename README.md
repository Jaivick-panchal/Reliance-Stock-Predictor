# Reliance Industries — Stock Price Predictor 🤖

A Machine Learning model that predicts whether Reliance Industries 
stock will go UP or DOWN the next day using Random Forest Classifier.

## Tools Used
- Python, Pandas — data preparation
- Scikit-learn — ML model (Random Forest)
- Matplotlib — visualization

## How It Works
1. Loads 2 years of NSE stock data (450 trading days)
2. Creates a Target — 1 if price goes UP next day, 0 if DOWN
3. Trains a Random Forest model on 80% of data
4. Tests predictions on remaining 20%

## Model Results
| Metric | Score |
|---|---|
| Accuracy | 51.11% |
| UP Recall | 80% |
| DOWN Precision | 64% |

## Feature Importance
| Feature | Importance |
|---|---|
| Daily Return | 20.9% |
| Volume | 20.2% |
| MA_20 | 20.0% |
| Close Price | 19.7% |
| MA_50 | 19.2% |

## Key Insight
Daily Return is the strongest predictor — yesterday's 
price movement is the best clue about tomorrow's direction.

