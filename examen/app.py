from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Cargar modelo y scaler
log_model = joblib.load("modelo_readmision.pkl")
scaler = joblib.load("scaler_readmision.pkl")
columnas_modelo = joblib.load("columnas_modelo.pkl")
columnas_entrada = [c for c in columnas_modelo if not c.startswith("readmitted")]

variables_clave = [
    'time_in_hospital',
    'num_lab_procedures',
    'num_procedures',
    'num_medications',
    'number_outpatient',
    'number_emergency',
    'number_inpatient',
    'number_diagnoses'
]

mapeo_inverso = {0: '<30', 1: '>30', 2: 'NO'}
mensajes = {
    0: "El paciente será readmitido en menos de 30 días.",
    1: "El paciente será readmitido después de 30 días.",
    2: "El paciente NO será readmitido."
}

@app.route("/", methods=["GET", "POST"])
def index():
    resultado = None
    probabilidades = None

    if request.method == "POST":
        entrada_usuario = {col: 0 for col in columnas_entrada}
        for col in variables_clave:
            valor = request.form.get(col, 0)
            entrada_usuario[col] = float(valor)

        df_usuario = pd.DataFrame([entrada_usuario])[columnas_entrada]
        df_usuario_scaled = scaler.transform(df_usuario)

        prediccion = log_model.predict(df_usuario_scaled)[0]
        probabilidades = log_model.predict_proba(df_usuario_scaled)[0]

        resultado = {
            "prediccion": mapeo_inverso[prediccion],
            "mensaje": mensajes[prediccion],
            "probabilidades": {mapeo_inverso[c]: p for c, p in zip(log_model.classes_, probabilidades)}
        }

    return render_template("index.html", variables=variables_clave, resultado=resultado)

if __name__ == "__main__":
    app.run(debug=True)
