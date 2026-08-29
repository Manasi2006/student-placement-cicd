import pickle


# Load trained model
with open("student_placement_model.pkl", "rb") as file:
    model = pickle.load(file)


# Take student input
cgpa = float(input("Enter CGPA: "))
attendance = float(input("Enter Attendance: "))
coding_score = float(input("Enter Coding Score: "))
projects = int(input("Enter Number of Projects: "))
internship = int(input("Enter Internship (1 = Yes, 0 = No): "))


# Create input data
student = [[
    cgpa,
    attendance,
    coding_score,
    projects,
    internship
]]


# Make prediction
prediction = model.predict(student)


# Display result
if prediction[0] == 1:
    print("Predicted Placement: PLACED")
else:
    print("Predicted Placement: NOT PLACED")