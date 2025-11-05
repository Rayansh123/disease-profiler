import pandas as pd
import numpy as np
import shap

class ClusterAwareExplainer:
    """
    Handles cluster-aware explanations for the disease risk model.
    Defined in a separate file to prevent PicklingErrors.
    """
    
    def __init__(self, model, kmeans, scaler, all_feature_names, lifestyle_features):
        self.model = model
        self.kmeans = kmeans
        self.scaler = scaler
        self.all_feature_names = all_feature_names
        self.lifestyle_features = lifestyle_features
        
        # Initialize the SHAP explainer
        self.explainer = shap.TreeExplainer(model)

    def _scale_data(self, patient_data_original):
        """Helper function to scale new incoming data"""
        if not isinstance(patient_data_original, pd.DataFrame):
             patient_data_original = pd.DataFrame(patient_data_original.values, columns=self.all_feature_names)
        
        patient_data_ordered = patient_data_original[self.all_feature_names]
        
        scaled_data = self.scaler.transform(patient_data_ordered)
        scaled_df = pd.DataFrame(scaled_data, columns=self.all_feature_names, index=patient_data_original.index)
        return scaled_df

    def get_cluster_profile(self, cluster_id, data_original_with_cluster):
        """Generate comprehensive cluster profile from ORIGINAL data"""
        cluster_data = data_original_with_cluster[data_original_with_cluster['cluster'] == cluster_id]
        
        if len(cluster_data) == 0:
            return {'size': 0, 'disease_risk': np.nan, 'description': 'Empty Cluster',
                    'averages': {}}

        profile = {
            'size': len(cluster_data),
            'disease_risk': cluster_data['disease_risk'].mean(),
            'description': self._describe_cluster(cluster_data),
            'averages': {
                'bmi': cluster_data['bmi'].mean(),
                'daily_steps': cluster_data['daily_steps'].mean(),
                'sleep_hours': cluster_data['sleep_hours'].mean(),
                'stress_level': cluster_data['stress_level'].mean(),
                'lifestyle_risk_score': cluster_data['lifestyle_risk_score'].mean(),
            }
        }
        return profile
    
    def _describe_cluster(self, cluster_data):
        """Generate human-readable cluster description"""
        if len(cluster_data) == 0:
            return "Unknown Lifestyle"
            
        avg_risk = cluster_data['lifestyle_risk_score'].mean()
        
        if avg_risk > 2.0:
            return "Active but High-Stress Lifestyle"
        else:
            return "Health-Conscious Balanced Lifestyle"

    def explain_individual(self, patient_data_original, full_data_original):
        """Generate cluster-aware individual explanation"""
        try:
            if not isinstance(patient_data_original, pd.DataFrame):
                patient_data_original = pd.DataFrame(patient_data_original.values, columns=self.all_feature_names)

            prediction = self.model.predict(patient_data_original)[0]
            probability = self.model.predict_proba(patient_data_original)[0][1]
            
            patient_data_scaled = self._scale_data(patient_data_original)
            patient_cluster_features = patient_data_scaled[self.lifestyle_features]
            patient_cluster = self.kmeans.predict(patient_cluster_features)[0]
            
            full_data_scaled = self._scale_data(full_data_original)
            full_cluster_features = full_data_scaled[self.lifestyle_features]
            
            full_data_with_cluster = full_data_original.copy()
            full_data_with_cluster['cluster'] = self.kmeans.predict(full_cluster_features)
            full_data_with_cluster['disease_risk'] = self.model.predict(full_data_original)
            
            cluster_profile = self.get_cluster_profile(patient_cluster, full_data_with_cluster)
            
            shap_values_output = self.explainer.shap_values(patient_data_original)
            
            # -----------------------------------------------------------------
            # ⬇️ THE FIX IS HERE ⬇️
            # The error "index 1 is out of bounds" means SHAP returned a list
            # with only ONE element (for the positive class), so we use index 0.
            shap_values_1d = shap_values_output[0][0]
            # -----------------------------------------------------------------
            
            explanation = {
                'prediction': int(prediction),
                'probability': float(probability),
                'cluster_id': int(patient_cluster),
                'cluster_description': cluster_profile['description'],
                'cluster_disease_risk': float(cluster_profile['disease_risk']),
                'key_factors': self._compare_to_cluster(patient_data_original.iloc[0], cluster_profile['averages'], shap_values_1d),
                'personalized_advice': self._generate_advice(patient_data_original.iloc[0], cluster_profile['averages'])
            }
            
            return explanation
            
        except Exception as e:
            # Add more detail to the error print
            import traceback
            print(f"❌ Error in explain_individual (Patient Index: {patient_data_original.index[0]}): {e}")
            traceback.print_exc() # This will print the full error trace
            
            return {
                'prediction': -1, 'probability': -1, 'cluster_id': -1,
                'cluster_description': 'Unable to determine lifestyle group',
                'cluster_disease_risk': 0.5, 'key_factors': [],
                'personalized_advice': ['System temporarily unavailable.']
            }
    
    def _compare_to_cluster(self, patient, cluster_avg, shap_values_1d):
        """Compare patient to cluster averages for key factors"""
        comparisons = []
        key_features = ['bmi', 'daily_steps', 'sleep_hours', 'stress_level', 'lifestyle_risk_score']
        
        shap_dict = dict(zip(self.all_feature_names, shap_values_1d))

        for feature in key_features:
            shap_val = shap_dict.get(feature, 0)
            
            if hasattr(shap_val, "__len__") and not isinstance(shap_val, str):
                shap_val = shap_val[0]

            if feature in patient.index and feature in cluster_avg and float(shap_val) != 0.0:
                patient_val = patient[feature]
                cluster_val = cluster_avg[feature]
                
                if pd.isna(patient_val) or pd.isna(cluster_val):
                    continue

                difference = patient_val - cluster_val
                difference_pct = (difference / (cluster_val + 1e-6)) * 100
                
                if abs(difference_pct) > 10:
                    comparisons.append({
                        'feature': feature,
                        'patient_value': float(patient_val),
                        'cluster_average': float(cluster_val),
                        'difference_percent': float(difference_pct),
                        'direction': 'higher' if difference > 0 else 'lower',
                        'impact': self._get_impact_direction(feature, difference)
                    })
        
        return sorted(comparisons, key=lambda x: abs(x['difference_percent']), reverse=True)[:3]
    
    def _get_impact_direction(self, feature, difference):
        """Determine if difference increases or decreases risk"""
        risk_increasing = ['bmi', 'stress_level', 'lifestyle_risk_score']
        risk_decreasing = ['daily_steps', 'sleep_hours']
        
        if feature in risk_increasing:
            return 'increases' if difference > 0 else 'decreases'
        elif feature in risk_decreasing:
            return 'decreases' if difference > 0 else 'increases'
        return 'affects'
    
    def _generate_advice(self, patient, cluster_avg):
        """Generate personalized advice based on cluster comparison"""
        advice = []
        
        if 'bmi' in patient and 'bmi' in cluster_avg and not pd.isna(patient['bmi']) and not pd.isna(cluster_avg['bmi']):
            if patient['bmi'] > cluster_avg['bmi'] * 1.1:
                advice.append(f"Your BMI ({patient['bmi']:.1f}) is high for your group ({cluster_avg['bmi']:.1f}). Focus on diet and exercise.")
        
        if 'daily_steps' in patient and 'daily_steps' in cluster_avg and not pd.isna(patient['daily_steps']) and not pd.isna(cluster_avg['daily_steps']):
            if patient['daily_steps'] < cluster_avg['daily_steps'] * 0.9:
                advice.append(f"Try to increase your daily steps ({patient['daily_steps']:.0f}) to match your group's average ({cluster_avg['daily_steps']:.0f}).")

        if 'sleep_hours' in patient and 'sleep_hours' in cluster_avg and not pd.isna(patient['sleep_hours']) and not pd.isna(cluster_avg['sleep_hours']):
            if patient['sleep_hours'] < cluster_avg['sleep_hours'] * 0.9:
                advice.append(f"Your sleep ({patient['sleep_hours']:.1f} hrs) is low for your group ({cluster_avg['sleep_hours']:.1f} hrs). Aim for more rest.")
        
        if 'stress_level' in patient and 'stress_level' in cluster_avg and not pd.isna(patient['stress_level']) and not pd.isna(cluster_avg['stress_level']):
            if patient['stress_level'] > cluster_avg['stress_level'] * 1.1:
                advice.append(f"Your stress level ({patient['stress_level']:.1f}) is high for your group ({cluster_avg['stress_level']:.1f}). Consider stress-reduction techniques.")
        
        return advice if advice else ["Your profile aligns well with your lifestyle group. Maintain these habits!"]
