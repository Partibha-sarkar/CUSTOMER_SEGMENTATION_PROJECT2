from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field , AliasChoices

from src.pipeline.predict_pipeline import PredictionPipeline


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_FILE = PROJECT_ROOT / "frontend" / "index.html"


class CustomerFeatures(BaseModel):
    Age: int
    Education: int
    Marital_Status: int= Field(validation_alias=AliasChoices( "Marital_Status","Marital_Statusd",))
    Parental_Status: int
    Child_Number: int
    Income: float
    Days_As_Customer: int
    Recency: int
    Total_Spent: float
    Wines: float
    Fruits: float
    Meat: float
    Fish: float
    Sweets: float
    Gold: float
    Web: int
    Catalog: int
    Store: int
    Discount_Purchases: int
    Total_Promo: int
    NumWebVisitsMonth: int

    model_config = {"extra": "ignore"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor = PredictionPipeline()
        predictor.get_trained_model()

        app.state.predictor = predictor
        app.state.model_loaded = True

        print("Customer prediction model loaded successfully.")

        yield

    except Exception as error:
        app.state.model_loaded = False
        print(f"Model loading failed: {error}")
        raise RuntimeError(
            "Unable to initialize the prediction pipeline."
        ) from error

    finally:
        if hasattr(app.state, "predictor"):
            del app.state.predictor


app = FastAPI(
    title="Customer Segmentation API",
    description="Customer segmentation using Machine Learning.",
    version="2.1.0",
    lifespan=lifespan,
)


from fastapi.exceptions import RequestValidationError

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    try:
        received_json = await request.json()
    except Exception:
        received_json = None

    print("\nVALIDATION FAILED")
    print("RECEIVED JSON:", received_json)
    print("VALIDATION ERRORS:", exc.errors())

    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "received_json": received_json,
            "missing_fields": [
                ".".join(str(part) for part in error["loc"][1:])
                for error in exc.errors()
                if error["type"] == "missing"
            ],
            "detail": exc.errors(),
        },
    )


@app.get("/", include_in_schema=False)
def frontend():
    if not FRONTEND_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail="Frontend index.html not found.",
        )

    return FileResponse(
        FRONTEND_FILE,
        media_type="text/html",
    )


@app.get("/status")
def status(request: Request):
    model_loaded = getattr(
        request.app.state,
        "model_loaded",
        False,
    )

    return {
        "status": "ok" if model_loaded else "model_not_loaded",
        "model_loaded": model_loaded,
    }


@app.post("/predict")
def predict(
    customer: CustomerFeatures,
    request: Request,
):
    try:
        if not getattr(
            request.app.state,
            "model_loaded",
            False,
        ):
            raise HTTPException(
                status_code=503,
                detail="Prediction model is not loaded.",
            )

        predictor = request.app.state.predictor
        input_data = customer.model_dump()

        print("\nRECEIVED CUSTOMER DATA:")
        print(input_data)

        result = predictor.predict(input_data)

        cluster = int(result["cluster"])
        category = str(result["category"])

        return {
            "success": True,
            "cluster": cluster,
            "category": category,
            "message": str(result["message"]),
        }

    except HTTPException:
        raise

    except (KeyError, TypeError, ValueError) as error:
        print(f"Prediction input/model error: {error}")

        raise HTTPException(
            status_code=422,
            detail="Prediction failed. Verify that all input values and trained feature names are valid.",
        ) from error

    except Exception as error:
        print(f"Unexpected prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An unexpected prediction error occurred.",
        ) from error
