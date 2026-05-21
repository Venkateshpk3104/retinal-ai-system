from rag.rag_pipeline import (
    generate_medical_report
)

report = generate_medical_report(

    "Diabetic Retinopathy",

    92.5
)

print(report)