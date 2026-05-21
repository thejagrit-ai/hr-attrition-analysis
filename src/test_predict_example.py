"""Simple example showing how to call `predict_attrition`.

This is a lightweight example, not a unit test. It demonstrates usage for
interview or portfolio purposes. It will fail if the `models/` artifacts
are not present; use it as an example or run after training the model.
"""
from predict import predict_attrition


if __name__ == "__main__":
    sample = {
        "Salary": 52000,
        "EngagementSurvey": 3.2,
        "EmpSatisfaction": 3,
        "Absences": 14,
        "DaysLateLast30": 4,
        "Department": "Production",
        "PerformanceScore": "Fully Meets"
    }

    try:
        res = predict_attrition(sample)
        print("Prediction example result:\n", res)
    except Exception as e:
        print("Example failed — ensure models are trained and saved in models/ :", e)
