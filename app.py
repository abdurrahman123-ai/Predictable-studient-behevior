

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder



studients= ['Ahmad','sara','khaled','saad','Abdurrahman','mohammad','wafaa','fatima','jamila','munir']
math_grades=[45,65,37,89,90,67,34,54,73,78]
science_grades=[78,54,34,78,90,98,76,43,23,44]
English_grades=[67,89,90,98,76,54,32,47,78,84]
behevior=['Good','bad','Good','bad','Good','bad','Good','bad','Good','bad',]
absences=[2,3,4,0,5,2,1,6,3,4]
issues=[0,2,1,3,1,0,0,2,10,3]


df=pd.DataFrame({
    'Studients': studients,
    'Math':math_grades,
    'Scinece':science_grades,
    'English':English_grades,
    'Behevior':behevior,
    'Absences':absences,
    'Issuse':issues
    
})


df.to_csv('student_data.csv',index=False)
#print(df)


le=LabelEncoder()#string to number
df['Behevior_Numeric']=le.fit_transform(df['Behevior'])
X = df[['Math','Scinece','English','Absences','Issuse']]
y = df['Behevior_Numeric']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,random_state=42)

model=LogisticRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)


new_student={
    'Math':85,
    'Scinece':44,
    'English':91,
    'Absences':0,
    'Issuse':0
    
}

new_student=pd.DataFrame([new_student])

new_student_predect=model.predict(new_student)

convert=le.inverse_transform(new_student_predect)

print(f'Behevior new studient is : {convert[0]}')













