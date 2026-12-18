#
#  Curso: Especialização em Inteligência Artificial Avançada - UFRGS  
#  Disciplina: IA004 — Aprendizado de Máquina Supervisionado  
#  Grupo: José Dirceu G. Ramos  
#  Trabalho: Dashboard interativo com modelo para predição de diabetes
#

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import io
import urllib.request
import urllib.error


# Configuração da página
st.set_page_config(
    page_title="Predição de Risco de Diabetes",
    page_icon="🩺",
    layout="wide",
)

# Colunas completas esperadas na entrada do ColumnTransformer do pipeline
ALL_PIPELINE_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

# Mapeamentos das escalas conforme diabetes_binary_health_indicators_BRFSS2015_variables_selected.txt
GEN_HLTH_OPTIONS = {
    1: "1 - Excelente (Excellent)",
    2: "2 - Muito boa (Very good)",
    3: "3 - Boa (Good)",
    4: "4 - Regular (Fair)",
    5: "5 - Ruim (Poor)",
}

AGE_OPTIONS = {
    1: "1 - 18 a 24 anos",
    2: "2 - 25 a 29 anos",
    3: "3 - 30 a 34 anos",
    4: "4 - 35 a 39 anos",
    5: "5 - 40 a 44 anos",
    6: "6 - 45 a 49 anos",
    7: "7 - 50 a 54 anos",
    8: "8 - 55 a 59 anos",
    9: "9 - 60 a 64 anos",
    10: "10 - 65 a 69 anos",
    11: "11 - 70 a 74 anos",
    12: "12 - 75 a 79 anos",
    13: "13 - 80 anos ou mais",
}

EDUCATION_OPTIONS = {
    1: "1 - Nunca frequentou a escola ou apenas jardim de infância",
    2: "2 - Ensino fundamental incompleto (1º ao 8º ano)",
    3: "3 - Ensino médio incompleto (9º ao 11º ano)",
    4: "4 - Ensino médio completo (Grade 12 ou GED)",
    5: "5 - Ensino superior incompleto ou técnico (1 a 3 anos)",
    6: "6 - Ensino superior completo (4 anos ou mais)",
}

INCOME_OPTIONS = {
    1: "1 - Menos de $10.000",
    2: "2 - $10.000 a menos de $15.000",
    3: "3 - $15.000 a menos de $20.000",
    4: "4 - $20.000 a menos de $25.000",
    5: "5 - $25.000 a menos de $35.000",
    6: "6 - $35.000 a menos de $50.000",
    7: "7 - $50.000 a menos de $75.000",
    8: "8 - $75.000 ou mais",
}

BINARY_OPTIONS = {
    0: "0 - Não (No)",
    1: "1 - Sim (Yes)",
}

MODEL_URL = (
    "https://raw.githubusercontent.com/dirceugrundler-maker/"
    "dashboard_diabetes_predictor/main/data/modelo_final_diabetes.joblib"
)

# Para carga do arquivo do modelo do github
@st.cache_resource
def load_model(model_url: str = MODEL_URL):
    """Baixa e carrega o pipeline treinado diretamente da URL remota."""
    with urllib.request.urlopen(model_url) as response:
        model_bytes = response.read()
    return joblib.load(io.BytesIO(model_bytes))

# Para carga do arquivo do modelo de diretório local
#@st.cache_resource
#def load_model(model_path: str = "modelo_final_diabetes.joblib"):
#    """Carrega o pipeline treinado do diretório local."""
#    return joblib.load(model_path)


def build_input_dataframe(selected_values: dict) -> pd.DataFrame:
    """
    Monta o DataFrame com todas as colunas esperadas pelo ColumnTransformer,
    preenchendo com np.nan as colunas descartadas posteriormente pelo SelectKBest.
    """
    row = {col: selected_values.get(col, np.nan) for col in ALL_PIPELINE_FEATURES}
    return pd.DataFrame([row], columns=ALL_PIPELINE_FEATURES)


def classify_bmi(bmi_val: float) -> str:
    """Retorna a faixa de classificação padrão da OMS para o IMC."""
    if bmi_val < 18.5:
        return "Abaixo do peso (< 18,5)"
    if bmi_val < 25.0:
        return "Peso normal (18,5 a 24,9)"
    if bmi_val < 30.0:
        return "Sobrepeso (25,0 a 29,9)"
    if bmi_val < 35.0:
        return "Obesidade Grau I (30,0 a 34,9)"
    if bmi_val < 40.0:
        return "Obesidade Grau II (35,0 a 39,9)"
    return "Obesidade Grau III (≥ 40,0)"


# Inicializa o estado da sessão para permitir sincronizar o BMI calculado com o formulário
if "bmi_input" not in st.session_state:
    st.session_state["bmi_input"] = 28.0

# Cabeçalho
st.title("🩺 Avaliação de Risco de Diabetes (BRFSS 2015)")
st.markdown(
    f"""
    **Curso:** Especialização em Inteligência Artificial Avançada - UFRGS  
    **Disciplina:** IA004 — Aprendizado de Máquina Supervisionado  
    **Grupo:** José Dirceu G. Ramos  
    """
)

st.caption(
    "⚠️ Importante: Este dashboard tem finalidade exclusivamente educacional e analítica, "
    "não substituindo avaliação ou diagnóstico médico profissional."
)

# Carregamento do modelo do github
try:
    model = load_model(MODEL_URL)
except urllib.error.URLError as e:
    st.error(
        f"Não foi possível baixar o modelo da URL informada: {e}. "
        "Verifique se o repositório é público e se o link está correto."
    )
    st.stop()
except ModuleNotFoundError as e:
    st.error(
        f"Dependência ausente no ambiente Python atual (`{e.name}`). "
        "Ative o ambiente virtual do projeto ou instale `scikit-learn==1.6.1`."
    )
    st.stop()

# Carregamento do modelo de diretório local
#try:
#    model = load_model("modelo_final_diabetes.joblib")
#except FileNotFoundError:
#    st.error(
#        "Arquivo `modelo_final_diabetes.joblib` não encontrado no diretório atual. "
#        "Certifique-se de executar o Streamlit na mesma pasta onde o modelo está salvo."
#    )
#    st.stop()
#except ModuleNotFoundError as e:
#    st.error(
#        f"Dependência ausente no ambiente Python atual (`{e.name}`). "
#        "Ative o ambiente virtual do projeto ou instale `scikit-learn==1.6.1`."
#    )
#    st.stop()

st.divider()

# Formulário com controles para as 12 variáveis selecionadas
with st.form("diabetes_prediction_form"):
    st.markdown(
    "Informe os indicadores de saúde abaixo e clique em **Executar Predição** "
    )
    st.subheader("Indicadores Clínicos e de Saúde")
    col1, col2, col3 = st.columns(3)

    with col1:
        bmi = st.number_input(
            label="BMI (Índice de Massa Corporal)",
            min_value=10.0,
            max_value=100.0,
            step=0.1,
            key="bmi_input",
            help="Body Mass Index (Índice de Massa Corporal em kg/m²).",
        )

        high_bp = st.selectbox(
            label="HighBP (Pressão Alta)",
            options=list(BINARY_OPTIONS.keys()),
            format_func=lambda x: BINARY_OPTIONS[x],
            help="0 = no high BP (sem pressão alta) | 1 = high BP (com pressão alta).",
        )

        high_chol = st.selectbox(
            label="HighChol (Colesterol Alto)",
            options=list(BINARY_OPTIONS.keys()),
            format_func=lambda x: BINARY_OPTIONS[x],
            help="0 = no high cholesterol (sem colesterol alto) | 1 = high cholesterol (com colesterol alto).",
        )

        veggies = st.selectbox(
            label="Veggies (Consumo de Vegetais)",
            options=list(BINARY_OPTIONS.keys()),
            format_func=lambda x: BINARY_OPTIONS[x],
            help="Consume Vegetables 1 or more times per day: 0 = no | 1 = yes.",
        )

    with col2:
        heart_disease = st.selectbox(
            label="HeartDiseaseorAttack (Doença Cardíaca ou Infarto)",
            options=list(BINARY_OPTIONS.keys()),
            format_func=lambda x: BINARY_OPTIONS[x],
            help="Coronary heart disease (CHD) or myocardial infarction (MI): 0 = no | 1 = yes.",
        )

        gen_hlth = st.selectbox(
            label="GenHlth (Saúde Geral)",
            options=list(GEN_HLTH_OPTIONS.keys()),
            index=2,
            format_func=lambda x: GEN_HLTH_OPTIONS[x],
            help=(
                "Would you say that in general your health is: scale 1-5 "
                "(1 = excellent, 2 = very good, 3 = good, 4 = fair, 5 = poor)."
            ),
        )

        phys_hlth = st.slider(
            label="PhysHlth (Dias de Saúde Física Ruim)",
            min_value=0,
            max_value=30,
            value=0,
            step=1,
            help=(
                "Now thinking about your physical health, which includes physical illness and injury, "
                "for how many days during the past 30 days was your physical health not good? (scale 0-30 days)."
            ),
        )

        diff_walk = st.selectbox(
            label="DiffWalk (Dificuldade para Caminhar)",
            options=list(BINARY_OPTIONS.keys()),
            format_func=lambda x: BINARY_OPTIONS[x],
            help="Do you have serious difficulty walking or climbing stairs? 0 = no | 1 = yes.",
        )

    with col3:
        phys_activity = st.selectbox(
            label="PhysActivity (Atividade Física)",
            options=list(BINARY_OPTIONS.keys()),
            index=1,
            format_func=lambda x: BINARY_OPTIONS[x],
            help="Physical activity in past 30 days - not including job: 0 = no | 1 = yes.",
        )

        age = st.selectbox(
            label="Age (Faixa Etária - _AGEG5YR)",
            options=list(AGE_OPTIONS.keys()),
            index=6,
            format_func=lambda x: AGE_OPTIONS[x],
            help=(
                "Escala _AGEG5YR (1 a 13): 1 = 18–24, 2 = 25–29, 3 = 30–34, 4 = 35–39, "
                "5 = 40–44, 6 = 45–49, 7 = 50–54, 8 = 55–59, 9 = 60–64, 10 = 65–69, "
                "11 = 70–74, 12 = 75–79, 13 = 80 or older."
            ),
        )

        education = st.selectbox(
            label="Education (Escolaridade - EDUCA)",
            options=list(EDUCATION_OPTIONS.keys()),
            index=4,
            format_func=lambda x: EDUCATION_OPTIONS[x],
            help=(
                "Education level (EDUCA scale 1-6): 1 = Never attended school or only kindergarten, "
                "2 = Grades 1-8 (Elementary), 3 = Grades 9-11 (Some high school), "
                "4 = Grade 12 or GED (High school graduate), 5 = College 1-3 years, "
                "6 = College 4 years or more (College graduate)."
            ),
        )

        income = st.selectbox(
            label="Income (Renda Anual - INCOME2)",
            options=list(INCOME_OPTIONS.keys()),
            index=4,
            format_func=lambda x: INCOME_OPTIONS[x],
            help=(
                "Income scale (INCOME2 scale 1-8): 1 = < $10,000, 2 = $10k–<$15k, "
                "3 = $15k–<$20k, 4 = $20k–<$25k, 5 = $25k–<$35k, 6 = $35k–<$50k, "
                "7 = $50k–<$75k, 8 = $75,000 or more."
            ),
        )

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button(
        "🔍 Executar Predição",
        type="primary",
        width='stretch',
    )

# Execução do modelo e exibição dos resultados
if submitted:
    user_inputs = {
        "BMI": float(bmi),
        "GenHlth": int(gen_hlth),
        "PhysHlth": int(phys_hlth),
        "Age": int(age),
        "Education": int(education),
        "Income": int(income),
        "HighBP": int(high_bp),
        "HighChol": int(high_chol),
        "Veggies": int(veggies),
        "HeartDiseaseorAttack": int(heart_disease),
        "PhysActivity": int(phys_activity),
        "DiffWalk": int(diff_walk),
    }

    input_df = build_input_dataframe(user_inputs)

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    prob_no_diabetes = float(probabilities[0])
    prob_diabetes = float(probabilities[1])

    st.divider()
    st.subheader("Resultado da Predição")

    res_col1, res_col2, res_col3 = st.columns([2, 1, 1])

    with res_col1:
        if prediction == 1:
            st.error(
                "**Classificação: `1` — Risco Elevado / Positivo para Diabetes**\n\n"
                "O modelo identificou combinação de indicadores associada à presença de diabetes."
            )
        else:
            st.success(
                "**Classificação: `0` — Baixo Risco / Negativo para Diabetes**\n\n"
                "O modelo identificou combinação de indicadores associada à ausência de diabetes."
            )

    with res_col2:
        st.metric(
            label="Probabilidade de Diabetes (Classe 1)",
            value=f"{prob_diabetes * 100:.2f}%",
        )

    with res_col3:
        st.metric(
            label="Probabilidade Sem Diabetes (Classe 0)",
            value=f"{prob_no_diabetes * 100:.2f}%",
        )

    st.progress(prob_diabetes, text=f"Score de probabilidade estimada: {prob_diabetes:.4f}")

    # 1) Janela aberta por default
    with st.expander("Ver valores enviados ao modelo", expanded=True):
        st.dataframe(pd.DataFrame([user_inputs]), width='stretch', hide_index=True)

# 2) Calculadora de BMI abaixo do resultado da predição
st.divider()
st.subheader("🧮 Calculadora de BMI (Índice de Massa Corporal)")
st.caption("Calcule seu BMI a partir do peso e da altura e aplique o resultado diretamente no formulário acima.")

calc_col1, calc_col2, calc_col3, calc_col4 = st.columns([1, 1, 1.3, 1.2])

with calc_col1:
    peso_kg = st.number_input(
        label="Peso (kg)",
        min_value=20.0,
        max_value=350.0,
        value=78.0,
        step=0.5,
        key="calc_peso",
    )

with calc_col2:
    altura_cm = st.number_input(
        label="Altura (cm)",
        min_value=100.0,
        max_value=250.0,
        value=170.0,
        step=1.0,
        key="calc_altura",
    )

altura_m = altura_cm / 100.0
bmi_calculado = round(peso_kg / (altura_m**2), 1)
faixa_bmi = classify_bmi(bmi_calculado)

with calc_col3:
    st.metric(
        label="BMI Calculado",
        value=f"{bmi_calculado:.1f} kg/m²",
        delta=faixa_bmi,
        delta_color="off",
    )

with calc_col4:
    st.markdown("<br>", unsafe_allow_html=True)

    def _apply_bmi():
        st.session_state["bmi_input"] = float(np.clip(bmi_calculado, 10.0, 100.0))

    st.button(
        "⬆️ Usar este BMI no formulário",
        on_click=_apply_bmi,
        width='stretch',
    )

# 3) Seção de resumo das informações sobre o modelo
st.divider()
st.subheader("ℹ️ Resumo sobre o Modelo")

clf = model.named_steps.get("clf")
selector = model.named_steps.get("selector")
sklearn_ver = getattr(model, "_sklearn_version", "1.6.1")
var_smoothing = getattr(clf, "var_smoothing", None)
k_features = getattr(selector, "k", 12)
class_priors = getattr(clf, "class_prior_", None)

info_col1, info_col2 = st.columns(2)

with info_col1:
    st.markdown(
        f"""
        - **Algoritmo Classificador:** `GaussianNB` (Naive Bayes Gaussiano)
        - **Arquivo do Modelo:** `modelo_final_diabetes.joblib` (`scikit-learn v{sklearn_ver}`)
        - **Dataset Base:** BRFSS 2015 (*Behavioral Risk Factor Surveillance System* — CDC)
        - **Fonte:** Kaggle - https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset  
        - **Variável Alvo (`Diabetes_binary`):** `0` (Sem diabetes) vs. `1` (Pré-diabetes ou diabetes)
        - **Seleção de Atributos:** `SelectKBest` com `mutual_info_classif` (`k = {k_features}` variáveis selecionadas de 21 originais)
        """
    )

with info_col2:
    priors_str = (
        f"Classe 0: `{class_priors[0]:.2%}` | Classe 1: `{class_priors[1]:.2%}`"
        if class_priors is not None
        else "Calculado a partir dos dados de treino"
    )
    smoothing_str = f"`{var_smoothing:.2e}`" if var_smoothing is not None else "`1e-09`"

    st.markdown(
        f"""
        - **Pré-processamento Numérico:** `SimpleImputer(strategy='median')` + `StandardScaler()`
        - **Pré-processamento Binário:** `SimpleImputer(strategy='most_frequent')`
        - **Hiperparâmetro (`var_smoothing`):** {smoothing_str}
        - **Distribuição a Priori (Treino):** {priors_str}
        - **Perfil de Desempenho:** Prioriza maior sensibilidade (*Recall*) na detecção da classe positiva, sendo adequado para triagem inicial e não como diagnóstico clínico definitivo.
        """
    )
