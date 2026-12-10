# Dynamic Retail Price Optimization

This project uses nonlinear programming to optimize the weekly prices of five bottled juice products from the Dominick's Finer Foods dataset. A Poisson demand model estimates sales based on product prices and seasonality. The project compares three optimization methods: SLSQP, trust-constr, and COBYLA. The goal is to maximize projected profit.

## How to run

```bash
python -m pip install -r requirements.txt
python retail_price_simple.py
```

Data: [Dominick's dataset (Bottled Juices)](https://www.chicagobooth.edu/research/kilts/research-data/dominicks)
