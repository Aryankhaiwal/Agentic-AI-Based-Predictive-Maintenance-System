"""CLI demo: train models, then run the agent graph on a degrading machine."""
import sys
from data_generator import generate_equipment_data
from ml_models import MaintenanceModels
from agents import MaintenanceAgentSystem, GeminiClient

if __name__ == "__main__":
    df = generate_equipment_data()
    models = MaintenanceModels()
    print("Training...", models.fit(df))
    models.save()

    eq = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 1690   # inside a degradation window
    hist = df[(df.equipment_id == eq) & (df.step <= step)].tail(60)

    system = MaintenanceAgentSystem(models, GeminiClient())
    print(f"\nGemini enabled: {system.llm.enabled}\n")
    print(system.run(eq, hist)["final_report"])
