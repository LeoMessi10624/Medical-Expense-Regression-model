import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

medical_df = pd.read_csv("medical.csv")
print(medical_df.to_string())

medical_df.info()
print(medical_df.describe())



sns.set_style("darkgrid")

matplotlib.rcParams["font.size"] = 14
matplotlib.rcParams["figure.figsize"] = (10, 6)
matplotlib.rcParams["figure.facecolor"] = "#00000000"

# fig= px.histogram(medical_df,
#                   x="age",
#                   nbins=47,
#                   title="Distribution of ages")

# fig.update_layout(bargap=0.1)
# fig.show()

# fig= px.histogram(medical_df,
#                   x="bmi",
#                   marginal="box",
#                   color_discrete_sequence=['red'],
#                   title="Distribution of bmi")

# fig.update_layout(bargap=0.1)
# fig.show()


# fig= px.histogram(medical_df,
#                   x="charges",
#                   color="smoker",
#                   marginal="box",
#                   color_discrete_sequence=['green','grey'],
#                   title="Distribution of charges")

# fig.update_layout(bargap=0.1)
# fig.show()

print(medical_df.smoker.value_counts())

# fig = px.histogram(medical_df,
#                x="smoker",
#                color="sex",
#                title="Smoker",
#                opacity=0.99)
# fig.show()

# fig = px.scatter(medical_df,
#                  x="age",
#                  y="charges",
#                  color="smoker",
#                  opacity=0.8,
#                  hover_data=["sex"],
#                  title="Age vs Charges")
# fig.update_traces(marker_size=10)
# fig.show()

# fig = px.scatter(medical_df,
#                  x="bmi",
#                  y="charges",
#                  color="smoker",
#                  opacity=0.8,
#                  hover_data=["sex"],
#                  title="bmi vs Charges")
# fig.update_traces(marker_size=10)
# fig.show()


# print(medical_df.charges.corr(medical_df.age))
# print(medical_df.charges.corr(medical_df.children))
# print(medical_df.charges.corr(medical_df.bmi))

# smoker_value = {"no":0 , "yes":1}
# smoker_numeric = medical_df.smoker.map(smoker_value)
# print(smoker_numeric)

# print(medical_df.charges.corr(smoker_numeric))
# print(medical_df.corr(numeric_only=True))

# sns.heatmap(medical_df.corr(numeric_only=True), cmap="Reds",annot=True)
# plt.title("Correlation Matrix")
# plt.show()


non_smoker_df = medical_df[medical_df.smoker=="no"]
# plt.title("Age vs Charges")
# sns.scatterplot(data= non_smoker_df, x="age" , y="charges" , alpha=0.7 , s=15)
# plt.show()

def estimate_charges(age,w,b):
    return w*age + b

w=250
b=-1500

print(estimate_charges(30,w,b))
ages = non_smoker_df.age
estimated_charges = estimate_charges(ages,w,b)

# plt.plot(ages,estimated_charges,"r-o")
# plt.xlabel("Ages")
# plt.ylabel("Charges")
# plt.show()




# tagrets = non_smoker_df.charges
# predictions = estimated_charges

def rmse(targets,predictions):
    return np.sqrt(np.mean(np.square(predictions-targets)))

# print(rmse(tagrets,predictions))




from sklearn.linear_model import LinearRegression

###Model 1
# model = LinearRegression()
# # help(model.fit)

# inputs = non_smoker_df[['age']]
# targets = non_smoker_df.charges

# model.fit(inputs,targets)

# print(model.predict(np.array([[23],[37],[61]])))

# predictions = model.predict(inputs)
# print(predictions)

# print(rmse(targets,predictions))

# print(model.coef_)
# print(model.intercept_)

# target = non_smoker_df.charges
# plt.plot(ages,predictions,"r", alpha =0.9)
# plt.scatter(ages,target,s=8,alpha=0.8)
# plt.xlabel("Ages")
# plt.ylabel("Charges")
# plt.legend(['Estimate','Actual'])
# plt.show()



##@Model 2

# inputs = non_smoker_df[['age' , 'bmi']]
# targets = non_smoker_df.charges

# model = LinearRegression().fit(inputs,targets)
# predictions = model.predict(inputs)

# print(predictions)
# print(model.coef_)
# print(model.intercept_)
# loss = rmse(predictions,targets)
# print(f"LOSS IS : {loss}")


###Model 3
# inputs = non_smoker_df[['age' , 'bmi' , 'children']]
# targets = non_smoker_df.charges

# model = LinearRegression().fit(inputs,targets)
# predictions = model.predict(inputs)

# print(predictions)
# print(model.coef_)
# print(model.intercept_)

# loss = rmse(predictions,targets)
# print(f"LOSS IS : {loss}")


smoker_code = {"no" : 0 , "yes" :1}
medical_df["smoker_code"] = medical_df.smoker.map(smoker_code)
# print(medical_df)

#####MOdel 4
# inputs = medical_df[['age' , 'bmi' , 'children', 'smoker_code']]
# targets = medical_df.charges

# model = LinearRegression().fit(inputs,targets)
# predictions = model.predict(inputs)

# print(predictions)
# print(model.coef_)
# print(model.intercept_)

# loss = rmse(predictions,targets)
# print(f"LOSS IS : {loss}")




sex_code = {"female" :0 , "male" : 1}
medical_df["sex_code"] = medical_df.sex.map(sex_code)
###model 5

# inputs = medical_df[['age' , 'bmi' , 'children', 'smoker_code', 'sex_code']]
# targets = medical_df.charges

# model = LinearRegression().fit(inputs,targets)
# predictions = model.predict(inputs)

# print(predictions)
# print(model.coef_)
# print(model.intercept_)

# loss = rmse(predictions,targets)
# print(f"LOSS IS : {loss}")


sns.barplot(medical_df, x="region" , y="charges")
# plt.show()


from sklearn import preprocessing

enc = preprocessing.OneHotEncoder()
enc.fit(medical_df[["region"]])
enc.categories_

one_hot = enc.transform(medical_df[["region"]]).toarray()
print(one_hot)

medical_df[['northeast' , 'northwest' , 'southeast' , 'southwest']] = one_hot

inputs = medical_df[['age' , 'bmi' , 'children', 'smoker_code', 'sex_code' ,'northeast' , 'northwest' , 'southeast' , 'southwest']]
targets = medical_df.charges

model = LinearRegression().fit(inputs,targets)
predictions = model.predict(inputs)

print(predictions)
print(model.coef_)
print(model.intercept_)

loss = rmse(predictions,targets)
print(f"LOSS IS : {loss}")


print(model.predict([[28,30,2,1,0,0,1,0,0]]))

print(model.coef_)
print(model.intercept_)
####WHY WRONG WEIGHTS APPLIED?????????????????????????????????????????
###you need to scale data (numerical data only not categorical data!).....................................................

from sklearn.preprocessing import StandardScaler
numeric_cols = ['age' , 'bmi' , 'children']
scaler =StandardScaler()
scaler.fit(medical_df[numeric_cols])

print(scaler.mean_)
print(scaler.var_)


scaled_inputs = scaler.transform(medical_df[numeric_cols])

cat_cols = [ 'smoker_code', 'sex_code' ,'northeast' , 'northwest' , 'southeast' , 'southwest']
categorical_data = medical_df[cat_cols].values




inputs = np.concatenate((scaled_inputs,categorical_data),axis=1)
targets = medical_df.charges

model = LinearRegression()
model.fit(inputs,targets)

predictions = model.predict(inputs)
final_loss = rmse(predictions,targets)

print(model.coef_)
print(model.intercept_)
print(f"Final LOSS IS : {final_loss}")

####USE 90% data to train and test on remaining 10%


## FINAL TESTINGGG ON NEW CUSTOMER

scaled_numeric = scaler.transform([[28, 30, 2]])
new_customer_scaled = np.concatenate(
    (scaled_numeric, [[1,0,0,1,0,0]]), axis=1
)

exists = np.any(np.all(inputs == new_customer_scaled, axis=1))
print(exists) #check if data already exists

new_customer = [[28,30,2,1,0,0,1,0,0]]
t = scaler.transform([[28,30,2]])
print(t)

CUSTOMER = model.predict([[-0.79795355, -0.10882659,  0.75107928,1,0,0,1,0,0]])
print(CUSTOMER)


## test/train split data

from sklearn.model_selection import train_test_split

inputs_train , inputs_test , targets_train , targets_test = train_test_split(inputs, targets, test_size=0.1, random_state=20)

model = LinearRegression().fit(inputs_train,targets_train)
predictions_test = model.predict(inputs_test)

test_loss = rmse(predictions_test,targets_test)
print(f"Test loss is : {test_loss}")


predictions_train = model.predict(inputs_train)
train_loss = rmse(predictions_train,targets_train)
print(f"Training loss is : {train_loss}")

# print(medical_df.to_string())