from pydantic import BaseModel,EmailStr,Field
from typing import Annotated,Optional

class Student(BaseModel):
    name:str='deepak',
    age:Optional[int]=None,
    email:EmailStr
    cgpa:float=Field(gt=0,lt=10,default=5,description="A decimal value representing cgpa of student")

new_student={'age':33,"email":"abc@gmail.com",'cgpa':9}

student=Student(**new_student)
print(dict(student))
print(student.model_dump_json())