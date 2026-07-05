from pydantic import BaseModel, Field

class CropRecommendationRequest(BaseModel):
    nitrogen: int = Field(..., description="Nitrogen content in soil")
    phosphorous: int = Field(..., description="Phosphorous content in soil")
    pottasium: int = Field(..., description="Potassium content in soil")
    ph: float = Field(..., description="pH value of the soil")
    temperature: float = Field(..., description="Temperature in celsius")
    humidity: float = Field(..., description="Relative humidity in percentage")
    rainfall: float = Field(..., description="Rainfall in mm")

class FertilizerRecommendationRequest(BaseModel):
    cropname: str = Field(..., description="Target crop name")
    nitrogen: int = Field(..., description="Current nitrogen level")
    phosphorous: int = Field(..., description="Current phosphorous level")
    pottasium: int = Field(..., description="Current potassium level")

class ChatMessageRequest(BaseModel):
    message: str = Field(..., description="The farmer's query message text")

class Citation(BaseModel):
    document: str = Field(..., description="Source document name")
    page: int = Field(..., description="Page number of the source chunk")

class ChatMessageResponse(BaseModel):
    response: str = Field(..., description="AI generated answer")
    citations: list[Citation] = Field(default_factory=list, description="Relevant document citations references")
