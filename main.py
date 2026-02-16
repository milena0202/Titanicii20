from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel

model = joblib.load('model.pkl')
scaler = joblib.load('scaler (1).pkl')

titanic_app = FastAPI()

class TitanicSchema(BaseModel):
    Pclass: int
    Sex: str
    Age: int
    SibSp: int
    Parch: int
    Fare: float
    Embarked: str

@titanic_app.post('/predict/', response_model=dict)
async def predict_titanic(titanic: TitanicSchema):
    titanic_dict = titanic.dict()

    sex = titanic_dict.pop('Sex')
    sex1_0 = [1 if sex == 'female' else 0]

    embarked = titanic_dict.pop('Embarked')
    embarked1_0 = [
        1 if embarked == 'Q' else 0,
        1 if embarked == "S" else 0,
    ]

    titanic_data = list(titanic_dict.values()) + sex1_0 + embarked1_0


    scaled_data = scaler.transform([titanic_data])
    pred = model.predict(scaled_data)[0]
    final_pred = 'Survivor' if pred == 1 else 'Not a survivor'
    return {"Answer": final_pred}


if __name__ == '__main__':
    uvicorn.run(titanic_app, host='127.0.0.1', port=8001)
