from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# =========================
# 1. 设置项目路径
# =========================

# 当前 train_model.py 所在的文件夹
BASE_DIR = Path(__file__).resolve().parent

# 数据文件路径
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"

# 模型保存文件夹
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

# 模型保存路径
MODEL_PATH = MODEL_DIR / "student_model.pkl"


# 检查数据路径是否正确
print("数据路径：", DATA_PATH)
print("文件是否存在：", DATA_PATH.exists())

if not DATA_PATH.exists():
    raise FileNotFoundError(f"没有找到数据文件：{DATA_PATH}")


# =========================
# 2. 读取数据
# =========================

df = pd.read_csv(DATA_PATH, sep=";")

print("数据读取成功！")
print("数据形状：", df.shape)
print("数据列名：")
print(df.columns.tolist())


# =========================
# 3. 选择特征和目标值
# =========================

features = [
    "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities",
    "higher", "internet", "romantic",
    "famrel", "freetime", "goout",
    "Dalc", "Walc", "health",
    "absences", "G1", "G2"
]

target = "G3"

X = df[features]
y = df[target]


# =========================
# 4. 区分类别特征和数值特征
# =========================

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numeric_features = X.select_dtypes(exclude=["object"]).columns.tolist()

print("类别特征：", categorical_features)
print("数值特征：", numeric_features)


# =========================
# 5. 数据预处理
# =========================

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)


# =========================
# 6. 建立机器学习模型
# =========================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ]
)


# =========================
# 7. 划分训练集和测试集
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# 8. 训练模型
# =========================

model.fit(X_train, y_train)


# =========================
# 9. 模型评估
# =========================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n模型训练完成！")
print(f"平均绝对误差 MAE: {mae:.2f}")
print(f"决定系数 R2: {r2:.2f}")


# =========================
# 10. 保存模型
# =========================

joblib.dump(model, MODEL_PATH)

print(f"\n模型已保存到：{MODEL_PATH}")
