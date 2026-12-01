import torch
import numpy as np
import nibabel as nib
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import plotly.graph_objects as go
from mpl_toolkits.axes_grid1 import make_axes_locatable
from skimage.metrics import normalized_mutual_information
import torch.nn.functional as F
import firebase_admin
from firebase_admin import credentials, firestore
import io
import tempfile
import base64
import re
import streamlit as st
import pandas as pd
import ast
import os
import pickle
import time
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from streamlit_echarts import st_echarts
from modelcode import *
from streamlit_option_menu import option_menu
import streamlit as st
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
# Firebase :
import firebase_admin
from firebase_admin import credentials
from firebase_admin import firestore
from firebase_admin import auth
# AI API
import google.generativeai as genai
import PIL.Image
import json



# Initialize Firebase app
if not firebase_admin._apps:
    cred = credentials.Certificate('serviceAccountKey.json')
    firebase_admin.initialize_app(cred)

db = firestore.client()

def create_user_collection():
    db.collection('users')


def register_user(username, email, password):
    # Create user in Firebase Authentication
    user = auth.create_user(
        email=email,
        password=password
    )

    # Store user data in Firestore
    user_data = {
        'Name': username,
        'Email': email,
        'Password': password
    }
    db.collection('users').document(user.uid).set(user_data)
###################################################
import random

def add_sample_patients(user_id):
    tumor_types = [
        "Glioblastoma Multiforme (GBM)", "Astrocytoma", "Oligodendroglioma", "Meningioma",
        "Ependymoma", "Medulloblastoma", "Schwannoma", "Pineoblastoma", "Craniopharyngioma",
        "Pituitary Adenoma", "Hemangioblastoma", "Choroid Plexus Tumor", "Lymphoma",
        "Germ Cell Tumor", "Metastatic Tumors", "Chordoma", "Other"
    ]

    medications_list = [
        "Dexamethasone", "Temozolomide", "Bevacizumab", "Carboplatin",
        "Carmustine (BCNU)", "Lomustine (CCNU)", "Vincristine", "Procarbazine",
        "Etoposide", "Phenytoin", "Levetiracetam"
    ]

    symptoms_list = [
        "Headache", "Nausea", "Vomiting", "Seizures", "Blurred Vision",
        "Weakness", "Memory Loss", "Difficulty Speaking", "Balance Problems",
        "Personality Changes"
    ]

    # List of human names (Arabic and European)
    european_fnames = [
    "Adrian", "Beatrice", "Carl", "Diana", "Erik", "Fiona", "Gustav",
    "Helena", "Ivan", "Julia", "Klaus", "Lara", "Marcus", "Nina", "Oscar",
    "Paula", "Quentin", "Rita", "Sebastian", "Theresa", "Ulrich", "Vera",
    "Walter", "Xenia", "Yvonne", "Zachary"
    ]
    european_lnames = [
        "Andersen", "Bauer", "Carlsson", "Dupont", "Eriksson", "Fischer",
        "Garcia", "Hansen", "Ivanov", "Jensen", "Klein", "Lopez", "Martinez",
        "Nielsen", "Olsen", "Petersen", "Quintana", "Rodriguez", "Schmidt",
        "Thomsen", "Ullrich", "Vargas", "Wagner", "Xavier", "Yilmaz", "Zimmerman"
    ]

    for i in range(15):
        # Randomly select a name from Arabic or European names
        fname = random.choice(european_fnames)
        lname = random.choice(european_lnames)

        # Randomly select a tumor type from the first 8 elements
        tumor_type = random.choice(tumor_types[:8])

        patient_data = {
            "Name": fname+' '+lname,
            "Age": random.randint(20, 80),
            "Tumor_Type": tumor_type,
            "Tumor_Size": round(random.uniform(1.0, 10.0), 2),
            "Medications": random.sample(medications_list, random.randint(1, 5)),
            "Symptoms": random.sample(symptoms_list, random.randint(1, 5)),
            "Treatment_Start_Date": (datetime.now() - timedelta(days=random.randint(1, 30))).strftime("%Y-%m-%d"),
            "Follow_up_Date": (datetime.now() + timedelta(days=random.randint(1, 30))).strftime("%Y-%m-%d"),
            "user_id": user_id
        }
        db.collection("patients").add(patient_data)

###################################################
def login_user(email, password):
    users_ref = db.collection('users')
    query = users_ref.where('Email', '==', email).where(
        'Password', '==', password).limit(1)
    results = query.get()
    if len(results) > 0:
        user = results[0].to_dict()
        add_sample_patients(results[0].id)
        return user
    else:
        return None
    
def register_page():
    st.title("📝 Registration Form")
    
    # Create a form for the registration
    with st.form(key="register_form"):
        reg_username = st.text_input("Username", placeholder="Enter your username")
        reg_email = st.text_input("Email", placeholder="Enter your email")
        reg_password = st.text_input("Password", type="password", placeholder="Enter your password")
        
        # Submit button inside the form
        submit_button = st.form_submit_button(label="Register")
    
    # Handle form submission
    if submit_button:
        if reg_username and reg_email and reg_password:  # Check if all fields are filled
            register_user(reg_username, reg_email, reg_password)
            st.success("Registration successful. Please proceed to login.")
            st.query_params['page'] = 'login'  # Redirect to the login page
            st.rerun()
        else:
            st.error("Please fill in all fields.")
    
    # Link to login page
    st.markdown("Already registered? [Click here to login](?page=login)")
        
def login_page():
    st.title("🔐 Login Form")
    
    # Create a form for the login
    with st.form(key="login_form"):
        login_email = st.text_input("Email", placeholder="Enter your email")
        login_password = st.text_input("Password", type="password", placeholder="Enter your password")
        remember_me = st.checkbox("Remember Me")
        
        # Submit button inside the form
        submit_button = st.form_submit_button(label="Login")
    
    if submit_button:
        # Basic input validation
        if not login_email or not login_password:
            st.warning("Please enter both email and password.")
        else:
            user = login_user(login_email, login_password)
            if user:
                st.session_state['user'] = user
                st.session_state['logged_in'] = True
                st.session_state['remember_me'] = remember_me  # Store the remember_me preference
                st.query_params['page'] = 'home'
                st.rerun()
            else:
                st.error("Invalid email or password. Please try again.")
    
    # Registration link
    st.markdown(
        "Don't have an account? [Click here to Register](?page=register)"
    )

def home_page(user):
    if user is None:
        st.warning("Invalid session. Please login again.")
        st.query_params.clear()
        st.query_params['page'] = 'login'
        st.rerun()
    else:
        st.title(f"Hello :blue[{user['Name']}]!")

    st.title('Brain Image Registration')

def get_connected_user_id():
    # Get the connected user's email from the Streamlit query params
    email = st.query_params.get("email", "")
    password = st.query_params.get("password", "")
    user = login_user(email, password)
    connected_email = user['Email']

    # Query the Firestore collection to get the user document based on the email
    users_ref = db.collection('users')
    query = users_ref.where('Email', '==', connected_email).limit(1)
    results = query.get()

    # Check if the user document exists
    if len(results) > 0:
        user = auth.get_user_by_email(connected_email)
        # Retrieve the user ID
        userID = user.uid
        st.session_state['user_id'] = userID
        # Print the UID
        return st.session_state['user_id']
    else:
        return None

def disconnect():
    st.session_state['logged_in'] = False
    st.session_state['user'] = None
    st.query_params.clear()
    st.query_params['page'] = "login"

def dashboard_page():
    st.title("🩺 Patient Dashboard")
    
    # Fetch data from Firestore
    patients_data = fetch_patients_data()
    registrations_data = fetch_registrations_data()

    # Combine data
    combined_data = combine_data(patients_data, registrations_data)

    # Convert to DataFrame
    df = pd.DataFrame(combined_data)
    
    # Date range filter with a container for better organization
    with st.container():
        st.subheader("📅 Date Range Filter")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=30))
        with col2:
            end_date = st.date_input("End Date", value=datetime.now())

    # Filter data based on date range
    df['registration_date'] = pd.to_datetime(df['registration_date'])
    filtered_df = df[(df['registration_date'].dt.date >= start_date) & (df['registration_date'].dt.date <= end_date)]

    # Display key metrics with icons and color emphasis
    st.subheader("📊 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("👥 Total Patients", len(filtered_df))
    with col2:
        responding_well = len(filtered_df[filtered_df['rwt'] == 'Yes'])
        st.metric("👍 Responding Well", responding_well, delta=f"{responding_well/len(filtered_df)*100:.1f}%")
    with col3:
        further_intervention = len(filtered_df[filtered_df['rfi'] == 'Yes'])
        st.metric("⚠️ Needs Intervention", further_intervention, delta=f"{further_intervention/len(filtered_df)*100:.1f}%")
    with col4:
        most_common_tumor = filtered_df['Tumor_Type'].mode().values[0] if not filtered_df.empty else "N/A"
        if most_common_tumor == "Glioblastoma Multiforme (GBM)":
            st.metric("🔬 Most Common Tumor", 'GBM')
        else:
            st.metric("🔬 Most Common Tumor", most_common_tumor)

    # Tumor type distribution
    st.subheader("📈 Tumor Type Distribution")
    tumor_counts = filtered_df['Tumor_Type'].value_counts()
    fig_tumor = px.bar(
        x=tumor_counts.index, 
        y=tumor_counts.values, 
        labels={'x': 'Tumor Type', 'y': 'Count'},
        color=tumor_counts.values,
        color_continuous_scale=px.colors.sequential.Agsunset
    )
    st.plotly_chart(fig_tumor, use_container_width=True)

    # Treatment distribution
    st.subheader("💊 Treatment Distribution")
    treatment_counts = filtered_df['Medications'].explode().value_counts()
    fig_treatment = px.pie(
        values=treatment_counts.values, 
        names=treatment_counts.index, 
        title="Treatment Distribution",
        color_discrete_sequence=px.colors.sequential.Agsunset
    )
    st.plotly_chart(fig_treatment, use_container_width=True)

    # Interactive filters with collapsible container
    with st.expander("🔍 Interactive Filters", expanded=False):
        # Tumor type filter
        selected_tumor_types = st.multiselect("Select Tumor Types", options=filtered_df['Tumor_Type'].unique())
        
        # Treatment filter
        all_treatments = set([item for sublist in filtered_df['Medications'] for item in sublist])
        selected_treatments = st.multiselect("Select Treatments", options=list(all_treatments))

        # Apply filters
        if selected_tumor_types:
            filtered_df = filtered_df[filtered_df['Tumor_Type'].isin(selected_tumor_types)]
        if selected_treatments:
            filtered_df = filtered_df[filtered_df['Medications'].apply(lambda x: any(treatment in x for treatment in selected_treatments))]

    # Display filtered results with a stylized table
    st.subheader("📋 Filtered Patient List")
    # Rename columns for clarity
    df.rename(columns={'rwt': 'Responding Well', 'rfi': 'Further Intervention'}, inplace=True)
    st.dataframe(filtered_df[['Name', 'Age', 'Tumor_Type', 'Medications', 'rwt', 'rfi']].style.background_gradient(cmap='Accent'))


def fetch_patients_data():
    # Fetch patients data from Firestore
    user = auth.get_user_by_email(st.session_state['user']['Email'])
    # Retrieve the user ID
    userID = user.uid
    patients_ref = db.collection('patients').where("user_id", "==", userID)
    patients = patients_ref.stream()
    return [patient.to_dict() for patient in patients]

def fetch_registrations_data():
    # Fetch registrations data from Firestore
    registrations_ref = db.collection('registrations')
    registrations = registrations_ref.stream()
    return [registration.to_dict() for registration in registrations]

def combine_data(patients_data, registrations_data):
    # Combine patients and registrations data
    combined_data = []
    for registration in registrations_data:
        patient = next((p for p in patients_data if p['Name'] == registration['patient_name']), None)
        if patient:
            combined_data.append({**patient, **registration})
    return combined_data

def patient_management_page():
    st.title("Patient Management")
    user = auth.get_user_by_email(st.session_state['user']['Email'])
        # Retrieve the user ID
    userID = user.uid
    tumor_types = [
        "Glioblastoma Multiforme (GBM)", "Astrocytoma", "Oligodendroglioma", "Meningioma",
        "Ependymoma", "Medulloblastoma", "Schwannoma", "Pineoblastoma", "Craniopharyngioma",
        "Pituitary Adenoma", "Hemangioblastoma", "Choroid Plexus Tumor", "Lymphoma",
        "Germ Cell Tumor", "Metastatic Tumors", "Chordoma", "Other"
    ]

    # List of commonly used medications for brain tumors
    medications_list = [
        "Dexamethasone", "Temozolomide", "Bevacizumab", "Carboplatin",
        "Carmustine (BCNU)", "Lomustine (CCNU)", "Vincristine", "Procarbazine",
        "Etoposide", "Phenytoin", "Levetiracetam"
    ]

    # List of common symptoms
    symptoms_list = [
        "Headache", "Nausea", "Vomiting", "Seizures", "Blurred Vision",
        "Weakness", "Memory Loss", "Difficulty Speaking", "Balance Problems",
        "Personality Changes"
    ]

    def add_patient():
        st.subheader("Add New Patient")

        # Initialize session state for form fields if they are not already initialized
        if 'clear_add_form' not in st.session_state:
            st.session_state.clear_add_form = False

        if 'add_name' not in st.session_state:
            st.session_state['add_name'] = ""
        if 'add_age' not in st.session_state:
            st.session_state['add_age'] = 0
        if 'add_tumor_type' not in st.session_state:
            st.session_state['add_tumor_type'] = tumor_types[0]  # Set to the first option in tumor_types
        if 'add_tumor_size' not in st.session_state:
            st.session_state['add_tumor_size'] = 0.0
        if 'add_medications' not in st.session_state:
            st.session_state['add_medications'] = []
        if 'add_symptoms' not in st.session_state:
            st.session_state['add_symptoms'] = []
        if 'add_treatment_start' not in st.session_state:
            st.session_state['add_treatment_start'] = None
        if 'add_follow_up' not in st.session_state:
            st.session_state['add_follow_up'] = None

        if st.session_state.clear_add_form:
            st.session_state.clear_add_form = False
            st.session_state['add_name'] = ""
            st.session_state['add_age'] = 0
            st.session_state['add_tumor_type'] = tumor_types[0]  # Reset to the first option
            st.session_state['add_tumor_size'] = 0.0
            st.session_state['add_medications'] = []
            st.session_state['add_symptoms'] = []
            st.session_state['add_treatment_start'] = None
            st.session_state['add_follow_up'] = None

        with st.form(key='add_patient_form'):
            # Input fields with session state variables
            name = st.text_input("Name", key="add_name")
            age = st.number_input("Age", min_value=0, max_value=120, key="add_age")
            tumor_type = st.selectbox("Tumor Type", tumor_types, key="add_tumor_type")
            tumor_size = st.number_input("Tumor Size (cm)", min_value=0.0, format="%.2f", key="add_tumor_size")
            selected_medications = st.multiselect("Select Medications", medications_list, key="add_medications")
            selected_symptoms = st.multiselect("Select Symptoms", symptoms_list, key="add_symptoms")
            treatment_start = st.date_input("Treatment Start Date", key="add_treatment_start")
            follow_up_date = st.date_input("Follow-up Date", key="add_follow_up")

            submit_button = st.form_submit_button(label='Add Patient')

        if submit_button:
            # Patient data to be stored
            patient_data = {
                "Name": name,
                "Age": age,
                "Tumor_Type": tumor_type,
                "Tumor_Size": tumor_size,
                "Medications": selected_medications,
                "Symptoms": selected_symptoms,
                "Treatment_Start_Date": treatment_start.strftime("%Y-%m-%d"),
                "Follow_up_Date": follow_up_date.strftime("%Y-%m-%d"),
                "user_id": st.session_state['user_id']
            }

            # Add patient to the database
            db.collection("patients").add(patient_data)
            st.success(f"Patient {name} added successfully!")
            time.sleep(1)

            # Set the flag to clear the form inputs
            st.session_state.clear_add_form = True
            st.rerun()


    # Function to view all patients
    def view_patients():
        st.subheader("View Patients")
        search_query = st.text_input("Search Patients", key="search_input")
        patients = db.collection("patients").where("user_id", "==", userID).stream()
        patient_data_list = []

        for patient in patients:
            patient_data = patient.to_dict()
            patient_data_list.append(patient_data)

        filtered_patients = [patient for patient in patient_data_list if any(search_query.lower() in str(value).lower() for value in patient.values())]

        for patient in filtered_patients:
            with st.expander(f"{patient['Name']} - {patient['Tumor_Type']}"):
                st.write(f"**Name:** {patient['Name']}")
                st.write(f"**Age:** {patient['Age']}")
                st.write(f"**Tumor Type:** {patient['Tumor_Type']}")
                st.write(f"**Tumor Size:** {patient['Tumor_Size']} cm")
                st.write(f"**Medications:** {', '.join(patient['Medications'])}")
                st.write(f"**Symptoms:** {', '.join(patient['Symptoms'])}")
                st.write(f"**Treatment Start Date:** {patient['Treatment_Start_Date']}")
                st.write(f"**Follow-up Date:** {patient['Follow_up_Date']}")

    # Function to update an existing patient
    def update_patient():
        st.subheader("Update Patient")

        if 'clear_update_form' not in st.session_state:
            st.session_state.clear_update_form = False

        patients = db.collection("patients").where("user_id", "==", userID).stream()
        patient_dict = {patient.id: patient.to_dict()['Name'] for patient in patients}
        selected_patient_id = st.selectbox("Select Patient", options=list(patient_dict.keys()), format_func=lambda x: patient_dict[x], key="patient_select_update")

        if selected_patient_id:
            patient_ref = db.collection("patients").document(selected_patient_id)
            patient_data = patient_ref.get().to_dict()

            # Reset the clear flag when a new patient is selected
            if st.session_state.clear_update_form:
                st.session_state.clear_update_form = False
                st.rerun()

            with st.form(key='update_patient_form'):
                name = st.text_input("Name", value=patient_data["Name"], key="update_name")
                age = st.number_input("Age", min_value=0, max_value=120, value=patient_data["Age"], key="update_age")
                tumor_type = st.selectbox("Tumor Type", tumor_types, index=tumor_types.index(patient_data["Tumor_Type"]), key="update_tumor_type")
                tumor_size = st.number_input("Tumor Size (cm)", min_value=0.0, format="%.2f", value=patient_data["Tumor_Size"], key="update_tumor_size")
                selected_medications = st.multiselect("Select Medications", medications_list, default=patient_data["Medications"], key="update_medications")
                selected_symptoms = st.multiselect("Select Symptoms", symptoms_list, default=patient_data["Symptoms"], key="update_symptoms")
                treatment_start = st.date_input("Treatment Start Date", value=pd.to_datetime(patient_data["Treatment_Start_Date"]), key="update_treatment_start")
                follow_up_date = st.date_input("Follow-up Date", value=pd.to_datetime(patient_data["Follow_up_Date"]), key="update_follow_up")

                submit_button = st.form_submit_button(label='Update Patient')

            if submit_button:
                updated_data = {
                    "Name": name,
                    "Age": age,
                    "Tumor_Type": tumor_type,
                    "Tumor_Size": tumor_size,
                    "Medications": selected_medications,
                    "Symptoms": selected_symptoms,
                    "Treatment_Start_Date": treatment_start.strftime("%Y-%m-%d"),
                    "Follow_up_Date": follow_up_date.strftime("%Y-%m-%d")
                }
                patient_ref.update(updated_data)
                st.success(f"Patient {name} updated successfully!")
                time.sleep(1)

                # Set the flag to clear the form inputs
                st.session_state.clear_update_form = True
                st.rerun()


    # Function to delete a patient
    def delete_patient():
        st.subheader("Delete Patient")
        patients = db.collection("patients").where("user_id", "==", userID).stream()
        patient_dict = {patient.id: patient.to_dict()['Name'] for patient in patients}
        selected_patient_id = st.selectbox("Select Patient", options=list(patient_dict.keys()), format_func=lambda x: patient_dict[x], key="patient_select_delete")

        if st.button("Delete Patient", key="delete_patient_button"):
            db.collection("patients").document(selected_patient_id).delete()
            st.success(f"Patient {patient_dict[selected_patient_id]} deleted successfully!")
            time.sleep(1)
            st.rerun()

    # Tabs for each operation
    tabs = st.tabs(["Add Patient", "View Patients", "Update Patient", "Delete Patient"])
    with tabs[0]:
        add_patient()
    with tabs[1]:
        view_patients()
    with tabs[2]:
        update_patient()
    with tabs[3]:
        delete_patient()

def registration_history_page():
    st.title("📜 Registration History")
    user = auth.get_user_by_email(st.session_state['user']['Email'])
    # Retrieve the user ID
    userID = user.uid
    # Fetch registration data from Firestore
    registration_data = db.collection("registrations").where("user_id", "==", userID).stream()
    registration_dict = {reg.id: reg.to_dict() for reg in registration_data}

    # Search fields
    search_name = st.text_input("Search by Patient Name")
    search_date = st.text_input("Search by Registration Date (YYYY-MM-DD)")
    search_plot_type = st.text_input("Search by Plot Type (e.g., Warped, Deformation Grid)")

    # Filter the registration data based on search criteria
    filtered_registrations = {
        reg_id: reg_data
        for reg_id, reg_data in registration_dict.items()
        if (search_name.lower() in reg_data['patient_name'].lower() if search_name else True) and
           (search_date in reg_data['registration_date'] if search_date else True) and
           (any(search_plot_type.lower() in plot_type.lower() for plot_type in reg_data['plots']) if search_plot_type else True)
    }
    # Display filtered registrations
    if not filtered_registrations:
        st.warning("No registrations found matching the search criteria.")
    else:
        for reg_id, reg_data in filtered_registrations.items():
            with st.expander(f"Patient: {reg_data['patient_name']+ ' - Date' + reg_data['registration_date']}"):
                st.write(f"**Patient Name:** {reg_data['patient_name']}")
                st.write(f"**Registration Date:** {reg_data['registration_date']}")
                # Display AI analysis
                if 'diagnosis' and 'rwt' and 'rfi' in reg_data:
                    st.warning("Disclaimer: The following AI analysis is for demonstration purposes only and should not be used for medical diagnosis.")
                    st.subheader("🤖 AI Analysis")
                    st.write(f"Responding well to treatment: {reg_data['rwt']}")
                    st.write(f"Requiring further intervention: {reg_data['rfi']}")
                    st.write(f"Diagnosis: {reg_data['diagnosis']}")

                # Display the saved plots
                st.subheader("📊 Plots")
                for plot_type, plot_data in reg_data['plots'].items():
                    if plot_type == 'interactive_surface':
                        # Handle the interactive surface plots separately
                        st.write("**Interactive Surface Plots**")
                        for view, html_file in plot_data.items():
                            st.write(f"**{view.capitalize()} View**")
                            try:
                                with open(html_file, 'r', encoding='utf-8') as f:
                                    html_content = f.read()
                                st.components.v1.html(html_content, height=600)
                            except Exception as e:
                                st.error(f"Error loading {view.capitalize()} View: {str(e)}")
                    else:
                        # Display non-interactive plots as images
                        st.write(f"**{plot_type.replace('_', ' ').capitalize()}**")
                        st.image(plot_data, use_column_width=True)

API_KEY = "AIzaSyDbo4SY03WTWOXYlNbGmg5iFw6n6D0rUfs"
genai.configure(api_key=API_KEY)

def new_registration_page():
    st.title("Brain Registration")
    user = auth.get_user_by_email(st.session_state['user']['Email'])
    # Retrieve the user ID
    userID = user.uid
    if 'step' not in st.session_state:
        st.session_state['step'] = 0
        st.session_state['form_data'] = {}
    steps = ["Select Patient", "Upload Fixed Image", "Upload Moving Image", "Choose Model", "Select Plots"]

    # Progress bar
    progress = (st.session_state['step'] + 1) / len(steps)
    st.progress(progress)

    # Display current step
    st.header(f"Step {st.session_state['step'] + 1}: {steps[st.session_state['step']]}")

    # Custom CSS to center buttons
    st.markdown("""
        <style>
        .stButton > button {
            display: block !important;
            margin: 0 auto !important;
        }
        </style>
        """, unsafe_allow_html=True)

    # Initialize warning message
    warning_message = ""

    # Form
    with st.form(key='wizard_form'):
        # Display warning at the top of the form
        if warning_message:
            st.warning(warning_message)

        if st.session_state['step'] == 0:
            patients_ref = db.collection('patients').where("user_id", "==", userID)
            patients = patients_ref.stream()
            patient_dict = {patient.id: patient.to_dict() for patient in patients}
            selected_patient_id = st.selectbox(
                "Select Patient",
                options=list(patient_dict.keys()),
                format_func=lambda x: patient_dict[x]['Name'],
                key="select_patient",
                help="Type to search for a patient"
            )
            st.session_state['form_data']['selected_patient_id'] = selected_patient_id
            st.session_state['form_data']['selected_patient_name'] = patient_dict[selected_patient_id]['Name']
            st.session_state['form_data']['patient_info'] = patient_dict[selected_patient_id]
        elif st.session_state['step'] == 1:
            fixed_image = st.file_uploader("Upload Fixed Image", type=["nii", "nii.gz"], key="fixed_image")
            st.session_state['form_data']['fixed_image'] = fixed_image
        elif st.session_state['step'] == 2:
            moving_image = st.file_uploader("Upload Moving Image", type=["nii", "nii.gz"], key="moving_image")
            st.session_state['form_data']['moving_image'] = moving_image
        elif st.session_state['step'] == 3:
            model_choice = st.selectbox("Select a Model for Registration", ["UNET", "VNET"], key="model_choice")
            st.session_state['form_data']['model_choice'] = model_choice
        elif st.session_state['step'] == 4:
            # Add plot selection checkboxes
            plot_options = ["Deformation Grid", "Streamlines", "Deformation Magnitude", "Interactive Surface"]
            selected_plots = st.multiselect("Select Additional Plots to Generate", plot_options, key="selected_plots")
            selected_plots.insert(0, "Warped")  # Always include "Warped" plot
            st.session_state['form_data']['selected_plots'] = selected_plots

        # Navigation buttons
        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            if st.session_state['step'] > 0:
                with st.container():
                    if st.form_submit_button("Back"):
                        st.session_state['step'] -= 1
                        st.rerun()
        with col3:
            if st.session_state['step'] < len(steps) - 1:
                with st.container():
                    if st.form_submit_button("Next"):
                        # Add validation for each step
                        if st.session_state['step'] == 0 and not st.session_state['form_data'].get('selected_patient_id'):
                            warning_message = "Please select a patient before proceeding."
                        elif st.session_state['step'] == 1 and not st.session_state['form_data'].get('fixed_image'):
                            warning_message = "Please upload a fixed image before proceeding."
                        elif st.session_state['step'] == 2 and not st.session_state['form_data'].get('moving_image'):
                            warning_message = "Please upload a moving image before proceeding."
                        else:
                            st.session_state['step'] += 1
                            st.rerun()
        with col2:
            if st.session_state['step'] == len(steps) - 1:
                with st.container():
                    if st.form_submit_button("Submit"):
                        # Initialize the progress bar and text
                        progress_bar = st.progress(10)
                        progress_text = st.empty()  # Create a placeholder for the text

                        # Update the text dynamically as the progress increases
                        progress_text.text("The registration is in progress: 10%")
                        if not st.session_state['form_data'].get('model_choice'):
                            st.error("Please choose a model before submitting.")
                        else:
                            # Create temporary files for the uploaded images
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".nii.gz") as temp_fixed_file:
                                temp_fixed_file.write(st.session_state['form_data']['fixed_image'].read())
                                temp_fixed_path = temp_fixed_file.name

                            with tempfile.NamedTemporaryFile(delete=False, suffix=".nii.gz") as temp_moving_file:
                                temp_moving_file.write(st.session_state['form_data']['moving_image'].read())
                                temp_moving_path = temp_moving_file.name

                            # Load and preprocess images
                            fixed_image = load_and_preprocess_image(temp_fixed_path)
                            moving_image = load_and_preprocess_image(temp_moving_path)

                            # Clean up temporary files
                            os.remove(temp_fixed_path)
                            os.remove(temp_moving_path)

                            # Load model and perform registration
                            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                            model = VoxelMorph3d(in_channels=2, use_gpu=torch.cuda.is_available()).to(device)
                            if st.session_state['form_data']['model_choice'] == "UNET":
                                model.load_state_dict(torch.load("unet_voxel_model", map_location=device))
                                model.eval()
                            else:
                                model.load_state_dict(torch.load("vnet_voxel_model", map_location=device))
                                model.eval()
                            with torch.no_grad():
                                warped_image, deformation_field = model(moving_image.to(device), fixed_image.to(device))

                            # Generate and visualize the selected plots
                            pid = st.session_state['form_data']['selected_patient_id']
                            plots = {}
                            
                            # Always generate Warped plot
                            results_fig = visualize_results(moving_image, fixed_image, warped_image, deformation_field)
                            st.pyplot(results_fig)
                            results_fig_path = 'plots/'+f'{pid}_Warped.png'
                            results_fig.savefig(results_fig_path)
                            plots["Warped"] = results_fig_path

                            for plot_type in st.session_state['form_data']['selected_plots']:
                                if plot_type == "Deformation Grid":
                                    deformation_grid_fig = plot_deformation_grid(deformation_field)
                                    st.pyplot(deformation_grid_fig)
                                    deformation_grid_fig.savefig('plots/'+f'{pid}_deformation.png')
                                    plots["deformation_grid"] = 'plots/'+f'{pid}_deformation.png'
                                elif plot_type == "Streamlines":
                                    streamlines_fig = plot_streamlines(deformation_field)
                                    st.pyplot(streamlines_fig)
                                    streamlines_fig.savefig('plots/'+f'{pid}_streamlines_fig.png')
                                    plots["streamlines"] = 'plots/'+f'{pid}_streamlines_fig.png'
                                elif plot_type == "Deformation Magnitude":
                                    deformation_magnitude_fig = plot_deformation_magnitude(deformation_field)
                                    st.pyplot(deformation_magnitude_fig)
                                    deformation_magnitude_fig.savefig('plots/'+f'{pid}_deformation_magnitude_fig.png')
                                    plots["deformation_magnitude"] = 'plots/'+f'{pid}_deformation_magnitude_fig.png'
                                elif plot_type == "Interactive Surface":
                                    interactive_plot_files = plot_interactive_surface(deformation_field, pid)
                                    for slice_type, html_file in interactive_plot_files.items():
                                        st.markdown(f"<a href='file://{os.path.abspath(html_file)}' target='_blank'>{slice_type} Interactive Plot</a>", unsafe_allow_html=True)
                                    plots["interactive_surface"] = interactive_plot_files

                            # Update to 50%
                            progress_bar.progress(50)
                            progress_text.text("The registration is in progress: 50%")

                            # Generate prompt for AI analysis
                            patient_info = st.session_state['form_data']['patient_info']
                            prompt = f"""
                            You are a doctor specializing in brain tumor diagnosis; based on the provided image(The Fixed image is before the patient take the treatment, and the moving Image is after taking the treatment), please diagnose and analyze the state of the patient: 
                            {patient_info['Name']}, Age: {patient_info['Age']}, Symptoms: {', '.join(patient_info['Symptoms'])}, Tumor Type: {patient_info['Tumor_Type']}, Tumor Size: {patient_info['Tumor_Size']} cm, Medications: {', '.join(patient_info['Medications'])}, 
                            Treatment Start Date: {patient_info['Treatment_Start_Date']}, Follow-up Date: {patient_info['Follow_up_Date']}. Provide a JSON object with keys "rwt" (responding well to treatment: Yes or No), 
                            "rfi" (requiring further intervention: Yes or No), and "diagnosis" with a brief summary of the patient's condition. 
                            Keep the analysis concise.
                            """

                            # Generate AI analysis
                            warped_image = PIL.Image.open(results_fig_path)
                            model = genai.GenerativeModel('gemini-1.5-flash',generation_config={"response_mime_type": "application/json"})
                            response = model.generate_content([prompt, warped_image])
                            ai_analysis = json.loads(response.text)
                            # Now, save the data to Firestore
                            registration_data = {
                                "patient_id": st.session_state['form_data']['selected_patient_id'],
                                "patient_name": st.session_state['form_data']['selected_patient_name'],
                                "registration_date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "rwt": ai_analysis["rwt"],
                                "rfi": ai_analysis["rfi"],
                                "diagnosis": ai_analysis["diagnosis"],
                                "plots": plots,
                                "user_id": userID
                            }

                            # Perform registration operation
                            db.collection("registrations").add(registration_data)
                            progress_bar.progress(90)
                            progress_text.text("🤖 AI Analysis : 90%")
                            time.sleep(1.5)
                            # Update to 100% when the registration is complete
                            progress_bar.progress(100)
                            progress_text.text("The registration is completed: 100%")
                            st.success("Registration completed successfully.")
                            time.sleep(1)
                            # Reset the form
                            st.session_state['step'] = 0
                            st.session_state['form_data'] = {}
                            st.rerun()

    # Display warning outside the form if it was set
    if warning_message:
        st.warning(warning_message)
def main():
    st.set_page_config(page_title="Brain Image Registration", layout="wide")

    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False

    if 'user' not in st.session_state:
        st.session_state['user'] = None

    page = st.query_params.get("page", "login")

    if page == "register":
        register_page()
    elif page == "login":
        if st.session_state['logged_in']:
            st.query_params['page'] = 'home'
            st.rerun()
        else:
            login_page()
    elif page == "home":
        if st.session_state['logged_in']:
            with st.sidebar:
                st.markdown("<hr>", unsafe_allow_html=True)
                st.markdown(
                    f"<h1>Signed as <span style='color:#1C83E1'>{st.session_state['user']['Name']}</span></h1>",
                    unsafe_allow_html=True
                )
                selected = option_menu(
                    "Main Menu",
                    ["Dashboard", "Patient Management", "Brain Registration", "Registration History"],
                    icons=["bar-chart", "folder", "gear", "file-text"],
                    menu_icon="cast",
                    default_index=0,
                )
                if st.button("Disconnect", on_click=disconnect):
                    st.rerun()

            if selected == "Dashboard":
                dashboard_page()
            elif selected == "Patient Management":
                patient_management_page()
            elif selected == "Brain Registration":
                new_registration_page()
            elif selected == "Registration History":
                registration_history_page()
        else:
            st.warning("Please login to access this page.")
            st.query_params['page'] = "login"
            st.rerun()

if __name__ == "__main__":
    main()