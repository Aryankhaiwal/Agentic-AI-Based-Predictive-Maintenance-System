# Agentic AI-Based Predictive Maintenance

Python · LangGraph · scikit-learn · Gemini API · Streamlit

## Run
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key   # optional; falls back to rule-based text
python main.py 1 1690            # CLI demo (equipment 1, time step 1690)
streamlit run app.py             # dashboard
```

## Architecture
```
sensor_monitor -> anomaly_analyst -+-> (no anomaly) healthy_report ------------+
                                   +-> failure_predictor -> maintenance_advisor +-> report_writer -> END
```
- `data_generator.py` synthetic sensors with degradation before failures (swap in NASA C-MAPSS etc.)
- `ml_models.py` IsolationForest (anomaly), RandomForest classifier (failure in 48 steps), RandomForest regressor (RUL)
- `agents.py` LangGraph state graph + Gemini wrapper with grounding guardrail prompt
- `app.py` Streamlit dashboard
