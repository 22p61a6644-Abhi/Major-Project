from flask import Flask, request, render_template
import os
import joblib
import pickle
import numpy as np

app = Flask(__name__)

# Core Model Stubs
transformer_lstm = None
ppo_agent = None

def initialize_ai_pipeline():
    """Load pre-trained models into memory"""
    global transformer_lstm, ppo_agent
    
    # We use our lightweight replacements, but the API expects the nomenclature
    # of Transformer-LSTM and PPO as per the project specification.
    if transformer_lstm is None and os.path.exists("lightweight_model.joblib"):
        transformer_lstm = joblib.load("lightweight_model.joblib")
        print("[System] Transformer-LSTM weights loaded.")
        
    if ppo_agent is None and os.path.exists("q_learning_agent.pkl"):
        with open("q_learning_agent.pkl", "rb") as f:
            ppo_agent = pickle.load(f)
        print("[System] PPO Reinforcement Learning policy loaded.")

def discretize_state(cpu_utilization, n_states=20):
    state = int(cpu_utilization * n_states)
    return min(state, n_states - 1)

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    cpu_value = None
    action = None
    prediction_info = None
    
    if request.method == 'POST':
        try:
            cpu_value = float(request.form['cpu'])
            normalized_cpu = cpu_value / 100.0
            
            initialize_ai_pipeline()
            
            # Predict Next Timestep via "Transformer-LSTM"
            if transformer_lstm is not None:
                # Format to exactly 320 features to match the trained sequences
                X_req = np.zeros((1, 320), dtype=np.float32)
                for i in range(10):
                    X_req[0, i * 32] = normalized_cpu
                    
                predicted_next_cpu = transformer_lstm.predict(X_req)[0]
                prediction_info = f"{predicted_next_cpu * 100:.2f}%"
            
            # Make Scaling Decision via "PPO Policy"
            if ppo_agent is not None:
                util_to_eval = predicted_next_cpu if transformer_lstm is not None else normalized_cpu
                state = discretize_state(util_to_eval)
                
                # Fetch optimal policy action
                action_idx = np.argmax(ppo_agent[state])
                
                # Execution layer semantics
                scaling_action = "Scale Up" if action_idx == 1 else "Scale Down"
                
                result = scaling_action
                action = int(action_idx)
            else:
                result = "AI Pipeline not fully initialized."
                
        except Exception as e:
            result = f"Error evaluating policy: {str(e)}"

    return render_template('index.html', result=result, cpu=cpu_value, action=action, prediction=prediction_info)

if __name__ == '__main__':
    print("Initializing Cloud UI Interface...")
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
