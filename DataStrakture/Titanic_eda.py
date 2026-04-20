import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

train = pd.read_csv('C:\\Users\\Debiprasad.samal\\DataStrakture\\train.csv' )
test = pd.read_csv('C:\\Users\\Debiprasad.samal\\DataStrakture\\test.csv')
gender_submission = pd.read_csv('C:\\Users\\Debiprasad.samal\\DataStrakture\\gender_submission.csv')

train.info() # details of each column and their data types
pd.set_option('display.max_columns', None)
print(train.head())
print(train.describe())# to find the statistical details of the numerical columns
print(train.describe(include='object'))# to find the statistical details of the categorical columns
print(train.shape)

#________Section 2 - Data Visualization________


print(train.isnull().sum().sort_values(ascending=False)) # to find the null values in each column
print(train[train['Sex'] == "female"].value_counts())
print(train['Sex'].value_counts())
print(train["Survived"].value_counts().describe())
print(train['Fare'].mean())
print(train['Age'].describe())

#_____________________Section 3 - Univariate Analysis_____________________

plt.figure(figsize=(8,5)) #Fare distribution
sns.histplot(train['Fare'].dropna(), bins=30, kde=True)
plt.title('Fare Distribution') 
plt.show()

sns.countplot(x="Pclass", data=train)# Passenger class distribution
plt.title('Passenger Class Distribution')
plt.show()

sns.countplot(x="Sex", data=train) # Gender distribution
plt.title("Gender Count")
plt.show()

#_____________________Section 4 - Bivariate Analysis_____________________

survive = train.groupby('Sex')['Survived'].mean() # to find the survival rate based on gender
print(survive)

sns.barplot(x="Sex", y="Survived", data=train)# Plotting Survival rate based on gender
plt.title("Survival Count")
plt.show()

passenger_survival = train.groupby('Pclass')['Survived'].mean() # to find the survival rate based on passenger class
print(passenger_survival)

sns.barplot(x='Pclass',y='Survived',data=train) # Plotting Survival rate based on passenger class   
plt.title("Survival count based on Passenger Class")
plt.show()

location_passenger = train.groupby('Embarked')['Survived'].mean() # to find the survival rate based on embarkation location 
print(location_passenger)

sns.barplot(x='Embarked',y='Survived', data=train) # plotting Survival rate based on embarkation location
plt.title("Survival count based on Embarkation Location")
plt.show()

sns.boxplot(x='Survived', y='Age', data=train) # Plotting Survival rate based on age
plt.title("Age VS Survival")
plt.show()

sns.boxplot(x='Survived', y='Fare', data=train) # Plotting Survival rate based on fare
plt.title("Fare VS Survival")
plt.show()

#_____________________Section 5 - Feature Practice and Deeper EDA_____________________

train['FamilySize'] = train['SibSp']+ train['Parch']+1 # creating a new feature family size by adding siblings/spouse and parents/children and adding 1 for the passenger himself/herself   
print(train.groupby('FamilySize')['Survived'].mean()) # to find the survival rate based on family size      

def age_group(age):
    if pd.isnull(age):
        return 'Unknown'
    elif age < 18:
        return 'Child'
    elif age < 60:
        return 'Adult'
    else:
        return 'Senior'
    
train['AgeGroup'] = train['Age'].apply(age_group) # creating a new feature age group by categorizing age into adult, senior and unknown 

print(train.groupby('AgeGroup')['Survived'].mean())

sns.barplot(x='AgeGroup', y = 'Survived', data = train )
plt.title("Avg Survival Age")
plt.show()

numeric_cols = train.select_dtypes(include=np.number)
numeric_cols.corr()

plt.figure(figsize=(10,6))
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()


