import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, fbeta_score, precision_recall_curve, confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import json
import mlflow
import mlflow.sklearn

np.random.seed(42)
from sklearn.model_selection import StratifiedKFold

# Best hyperparameters after GridSearchCV
# min_child_weight re-checked with 5-fold CV: 10 gives a small but consistent gain over 5 (AUC, recall, precision)
best_hyperparameters = {
    'classifier__colsample_bytree': 0.9,
    'classifier__learning_rate': 0.03,
    'classifier__max_depth': 4,
    'classifier__min_child_weight': 10,
    'classifier__n_estimators': 200,
    'classifier__random_state': 42,
    'classifier__scale_pos_weight': 6.0,
    'classifier__subsample': 0.8
}

optimal_default_threshold = 0.60

class BankRecoveryModel:

    def __init__(self):
        self.pipeline = None
        self.feature_names = None
        self.categorical_features = ['collateral_type', 'business_sector']
        self.numerical_features = None

        # BCEAO classification thresholds
        self.classification_thresholds = {
            'PERFORMING': (0, 30),
            'WATCH_LIST': (31, 90),
            'SUBSTANDARD': (91, 180),
            'DOUBTFUL': (181, 360),
            'LOSS': (361, float('inf'))
        }

        # BCEAO regulatory provision rates
        self.provision_rates = {
            'PERFORMING': 0.01,
            'WATCH_LIST': 0.20,
            'SUBSTANDARD': 0.50,
            'DOUBTFUL': 0.75,
            'LOSS': 1.00
        }

    def _build_pipeline(self):
        """
        Build the pipeline
        """
        # Preprocessor
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', RobustScaler(), self.numerical_features),
                ('cat', OneHotEncoder(drop='first', sparse_output=False), self.categorical_features)
            ],
            remainder='passthrough'
        )

        # Full pipeline
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='auc',
                random_state=42
            ))
        ])

        return pipeline


    def compare_baselines(self, X_train, y_train, X_test, y_test, target_recall=0.70):
        """Compare XGBoost against simple baselines (same preprocessing)"""

        cols_to_drop = ['client_id', 'account_id']
        cols_present = [col for col in cols_to_drop if col in X_train.columns]
        if cols_present:
            X_train = X_train.drop(cols_present, axis=1)
            X_test = X_test.drop(cols_present, axis=1)

        if self.numerical_features is None:
            self.feature_names = X_train.columns.tolist()
            self.numerical_features = [col for col in self.feature_names if col not in self.categorical_features]

        xgb_params = {k.replace('classifier__', ''): v for k, v in best_hyperparameters.items()}

        candidates = {
            'logistic_regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
            'random_forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                    class_weight='balanced', random_state=42, n_jobs=-1),
            'xgboost': xgb.XGBClassifier(objective='binary:logistic', eval_metric='auc', **xgb_params)
        }

        print("\n" + "="*70)
        print(f"Baseline comparison (threshold set so each model reaches recall ~ {target_recall:.0%})")
        print("="*70)
        print(f"{'Model':<22}{'AUC':>8}{'Thr':>7}{'Recall':>9}{'Precision':>11}{'F1':>7}{'F2':>7}")

        results = {}
        for name, clf in candidates.items():
            pipeline = self._build_pipeline()
            pipeline.set_params(classifier=clf)
            pipeline.fit(X_train, y_train)
            y_proba = pipeline.predict_proba(X_test)[:, 1]

            # same recall for everyone, then see who pays the least in precision
            precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
            idx = np.argmin(np.abs(recalls[:-1] - target_recall))
            thr = float(thresholds[idx])
            y_pred = (y_proba >= thr).astype(int)

            results[name] = {
                'auc_roc': roc_auc_score(y_test, y_proba),
                'threshold': thr,
                'recall': recall_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred),
                'f2_score': fbeta_score(y_test, y_pred, beta=2)
            }
            r = results[name]
            print(f"{name:<22}{r['auc_roc']:>8.4f}{r['threshold']:>7.2f}{r['recall']:>9.3f}"
                  f"{r['precision']:>11.3f}{r['f1_score']:>7.3f}{r['f2_score']:>7.3f}")

            try:
                mlflow.set_tracking_uri("http://localhost:5001")
                mlflow.set_experiment("bank_recovery")
                with mlflow.start_run(run_name=f"baseline_{name}"):
                    mlflow.log_param("model", name)
                    mlflow.log_param("target_recall", target_recall)
                    mlflow.log_metrics(r)
            except Exception as e:
                print(f"MLflow logging skipped: {e}")

        best_model = max(results, key=lambda m: results[m]['f2_score'])
        print(f"\nBest model on F2 (recall weighted): {best_model}")

        return results


    def train(self, X_train, y_train, X_test, y_test, skip_gridsearch=True):
        """Train the XGBoost model"""

        cols_to_drop = ['client_id', 'account_id']
        cols_present = [col for col in cols_to_drop if col in X_train.columns]
        if cols_present:
            X_train = X_train.drop(cols_present, axis=1)
            X_test = X_test.drop(cols_present, axis=1)

        self.feature_names = X_train.columns.tolist()
        self.numerical_features = [col for col in self.feature_names if col not in self.categorical_features]

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        base_pipeline = self._build_pipeline()

        if skip_gridsearch:

          for param, value in best_hyperparameters.items():
            print(f" {param}: {value}")

          base_pipeline.set_params(**best_hyperparameters)

          base_pipeline.fit(X_train, y_train)

          self.pipeline = base_pipeline

        else:

          # Grid parameters ('classifier__' prefix to access the model in the pipeline)
          scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
          param_grid = {
                  'classifier__scale_pos_weight': [
                      scale_pos_weight * 0.6,
                      scale_pos_weight * 0.9,
                      scale_pos_weight,
                      scale_pos_weight * 1.2,
                      scale_pos_weight * 1.5
                  ],
                  'classifier__max_depth': [4, 5, 6],
                  'classifier__learning_rate': [0.03, 0.05, 0.1],
                  'classifier__min_child_weight': [1, 3, 5],
                  'classifier__n_estimators': [200, 300, 500],
                  'classifier__subsample': [0.7, 0.8, 0.9],
                  'classifier__colsample_bytree': [0.7, 0.8, 0.9],
                  'classifier__random_state': [42]
              }
          # F2-score to prioritize recall
          from sklearn.metrics import make_scorer, fbeta_score
          f2_scorer = make_scorer(fbeta_score, beta=2)

          # GridSearchCV on the full pipeline
          grid_search = GridSearchCV(
              estimator=base_pipeline,
              param_grid=param_grid,
              scoring=f2_scorer,
              cv=5,
              verbose=1,
              n_jobs=-1
          )

          grid_search.fit(X_train, y_train)

          print(f"\nBest F2-Score (CV): {grid_search.best_score_:.4f}")
          print("\nBest hyperparameters:")
          for param, value in grid_search.best_params_.items():
              print(f"   {param}: {value}")

        # Save the best pipeline
          self.pipeline = grid_search.best_estimator_

        # Predictions with the pipeline
        self.y_proba = self.pipeline.predict_proba(X_test)[:, 1]
        self.y_pred = (self.y_proba >= optimal_default_threshold).astype(int)

        # Metrics

        print("\n" + "="*70)
        print("Performance on test set")
        print("="*70)
        print(classification_report(y_test, self.y_pred,
                                   target_names=['Healthy', 'Default'],
                                   digits=3))

        auc_score = roc_auc_score(y_test, self.y_proba)
        recall = recall_score(y_test, self.y_pred)
        precision = precision_score(y_test, self.y_pred)
        f1 = f1_score(y_test, self.y_pred)
        
        # MLflow tracking
        try:
            mlflow.set_tracking_uri("http://localhost:5001")
            mlflow.set_experiment("bank_recovery")

            with mlflow.start_run(run_name="xgboost_baseline_skip_gridsearch"):
                mlflow.log_params(best_hyperparameters)
                mlflow.log_param("optimal_default_threshold", optimal_default_threshold)
                mlflow.log_param("skip_gridsearch", skip_gridsearch)

                mlflow.log_metric("auc_roc", auc_score)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("f1_score", f1)

                mlflow.sklearn.log_model(
                    self.pipeline,
                    name="recovery_model",
                    skops_trusted_types=[
                        "xgboost.core.Booster",
                        "xgboost.sklearn.XGBClassifier",
                    ],
                )
        except Exception as e:
            print(f"MLflow logging skipped: {e}")
        

        print(f"\nMetrics:")
        print(f"Auc score: {auc_score:.2%}")
        print(f"Recall: {recall:.2%} ")
        print(f"Precision: {precision:.2%}")
        print(f"F1-Score:  {f1:.2%}")

        return self


    def _classify_by_delay(self, delay_days):
        """Classify according to BCEAO standards"""
        for classification, (min_d, max_d) in self.classification_thresholds.items():
            if min_d <= delay_days <= max_d:
                return classification
        return 'LOSS'

    def _calculate_provision_rate(self, classification):
        """Return the regulatory provision rate"""
        return self.provision_rates.get(classification, 1.0)

    def _determine_strategy(self, current_classification, future_classification,
                              current_delay_days):
        """Determine the recovery strategy"""

        if future_classification == 'LOSS':
            return {
                'strategy': 'Immediate Litigation',
                'action': 'Urgent Legal Proceedings',
                'urgency': 'Critical',
                'channel': 'Lawyer / Court'
            }

        elif future_classification == 'DOUBTFUL':
            return {
                'strategy': 'Pre-litigation Procedures',
                'action': 'Collateral activation / Formal notice + Bailiff',
                'urgency': 'Very High',
                'channel': 'Legal Department'
            }

        elif future_classification == 'SUBSTANDARD':
            return {
                'strategy': 'Urgent Preventive Intervention',
                'action': 'Strict payment plan negotiation + weekly follow-up',
                'urgency': 'High',
                'channel': 'Phone Call + Branch Appointment'
            }

        elif future_classification == 'WATCH_LIST':

            if current_classification == 'WATCH_LIST':
                if current_delay_days >= 60:
                    return {
                        'strategy': 'Enhanced Monitoring',
                        'action': 'Proactive reminders + payment plan proposal',
                        'urgency': 'Medium-High',
                        'channel': 'Phone Call + Email'
                    }
                else:
                    return {
                        'strategy': 'Active Monitoring',
                        'action': 'Regular reminders + payment verification',
                        'urgency': 'Medium',
                        'channel': 'Email/SMS + Call if no response'
                    }

            elif current_classification == 'PERFORMING':
                return {
                    'strategy': 'Proactive Prevention',
                    'action': 'Preventive contact + installment reminder',
                    'urgency': 'Medium',
                    'channel': 'Courtesy Phone Call + Email'
                }

        else:  # future_classification == 'PERFORMING'
            return {
                'strategy': 'Standard Follow-up',
                'action': 'Routine monthly monitoring',
                'urgency': 'Low',
                'channel': 'Automated Email/SMS'
            }

    def _calculate_recovery_rate(
        self,
        classification,
        collateral,
        sector,
        debt_ratio,
        seniority_months,
        monthly_income,
        num_incidents,
        account_balance,
        on_time_payment_rate,
        consecutive_delays
    ):
        """
        Calculate estimated recovery rate using a formula based on observable factors.
        Based on BCEAO statistics and UEMOA banking practices.
        """

        # 1. Base rate by BCEAO classification (historical data)
        BASE_RATE = {
            'PERFORMING': 0.95,
            'WATCH_LIST': 0.80,
            'SUBSTANDARD': 0.60,
            'DOUBTFUL': 0.35,
            'LOSS': 0.15
        }

        rate = BASE_RATE.get(classification, 0.50)

        # 2. Collateral impact (UEMOA bank statistics)
        COLLATERAL_FACTOR = {
            'MORTGAGE': 1.30,      # +30% (tangible asset)
            'PLEDGE': 1.20,        # +20% (deposit/securities)
            'GUARANTEE': 1.10,     # +10% (third-party commitment)
            'NONE': 0.70           # -30% (nothing to seize)
        }
        rate *= COLLATERAL_FACTOR.get(collateral, 1.0)

        # 3. Sector impact (BCEAO observations)
        SECTOR_FACTOR = {
            'PUBLIC_SECTOR': 1.15,      # Guaranteed salary
            'REGULATED_SECTOR': 1.10,   # Stable income
            'INDUSTRY': 1.00,           # Neutral
            'TELECOMS': 1.00,           # Neutral
            'SERVICES': 0.95,           # Slight volatility
            'TRADE': 0.90,              # Variable flows
            'CONSTRUCTION': 0.85,       # Dependency
            'TRANSPORT': 0.80,          # High costs
            'AGRICULTURE': 0.70,        # Seasonality
            'INFORMAL': 0.60            # Very difficult
        }
        if sector:
            rate *= SECTOR_FACTOR.get(sector, 1.0)

        # 4. Banking seniority impact (loyal clients pay better)
        if seniority_months >= 120:      # 10+ years
            rate *= 1.10
        elif seniority_months >= 60:     # 5-10 years
            rate *= 1.05
        elif seniority_months < 12:      # < 1 year
            rate *= 0.90

        # 5. Debt ratio impact (repayment capacity)
        if debt_ratio > 0.80:
            rate *= 0.75              # Over-indebted
        elif debt_ratio > 0.60:
            rate *= 0.85              # Heavily indebted
        elif debt_ratio < 0.30:
            rate *= 1.10              # Low indebtedness

        # 6. Incident history impact
        if num_incidents >= 3:
            rate *= 0.80              # Poor history
        elif num_incidents >= 1:
            rate *= 0.90              # Some incidents

        # 7. Account balance impact (relative to income - CORRECTED)
        savings_ratio = account_balance / monthly_income if monthly_income > 0 else 0

        if savings_ratio >= 3.0:
            rate *= 1.15              # Excellent savings capacity
        elif savings_ratio >= 2.0:
            rate *= 1.10              # Good capacity
        elif savings_ratio >= 1.0:
            rate *= 1.05              # Adequate capacity
        elif savings_ratio >= 0:
            rate *= 1.00              # Neutral
        else:  # savings_ratio < 0
            rate *= 0.85              # Overdrawn

        # 8. On-time payment rate impact
        if on_time_payment_rate >= 0.90:
            rate *= 1.12              # Excellent punctuality history
        elif on_time_payment_rate >= 0.75:
            rate *= 1.05              # Good history
        elif on_time_payment_rate < 0.50:
            rate *= 0.75              # Poor punctuality history

        # 9. Consecutive delays impact
        if consecutive_delays >= 5:
            rate *= 0.70              # Advanced default spiral
        elif consecutive_delays >= 3:
            rate *= 0.80              # Default spiral
        elif consecutive_delays >= 2:
            rate *= 0.90              # Beginning of difficulties

        # Clamp between 1% and 100%
        return min(1.0, max(0.01, rate))


    def predict_recovery(self, client_data):
        """
        Complete prediction for a client with all metrics.

        Returns all recovery information.
        """

        client_df = client_data.copy()

        collateral_type = None
        if 'collateral_type' in client_df.columns:
            collateral_type = client_df['collateral_type'].iloc[0]

        business_sector = None
        if 'business_sector' in client_df.columns:
            business_sector = client_df['business_sector'].iloc[0]


        cols_to_drop = ['client_id', 'account_id', 'PAYMENT_DEFAULT']
        for col in cols_to_drop:
            if col in client_df.columns:
                client_df = client_df.drop(col, axis=1)

        client_df = client_df[self.feature_names]

        deterioration_prob = self.pipeline.predict_proba(client_df)[0][1]

        # Current client data
        current_delay_days = int(client_data['days_since_last_payment'].iloc[0])
        seniority_months = client_df['seniority_months'].iloc[0] if 'seniority_months' in client_df.columns else 24
        remaining_bal = float(client_data['remaining_balance'].iloc[0])
        unpaid_installments = int(client_data['unpaid_installments'].iloc[0])
        num_incidents = client_df['payment_incidents'].iloc[0] if 'payment_incidents' in client_df.columns else 0
        account_balance = client_df['main_account_balance'].iloc[0] if 'main_account_balance' in client_df.columns else 0
        monthly_income = client_df['monthly_income'].iloc[0] if 'monthly_income' in client_df.columns else 0
        debt_ratio = float(client_data['debt_ratio'].iloc[0])

        # Extract on_time_payment_rate and consecutive_delays
        on_time_payment_rate = client_df['on_time_payment_rate'].iloc[0] if 'on_time_payment_rate' in client_df.columns else 0.0
        consecutive_delays = client_df['consecutive_delays'].iloc[0] if 'consecutive_delays' in client_df.columns else 0

        # Current classification
        current_classification = self._classify_by_delay(current_delay_days)
        current_provision_rate = self._calculate_provision_rate(current_classification)

        # 30-DAY PREDICTION
        # Estimate delay evolution based on behavior
        if deterioration_prob < 0.2:
            # Very low risk: improvement likely
            degradation = -int(10 * (1 - deterioration_prob))
        elif deterioration_prob < 0.4:
            # Low risk: slight degradation
            degradation = int(25 * deterioration_prob)
        elif deterioration_prob < 0.7:
            # Medium risk: moderate degradation
            degradation = int(60 * deterioration_prob)
        else:
            # High risk: strong degradation
            degradation = int(90 * deterioration_prob)

        future_days = max(0, current_delay_days + degradation)
        future_classification = self._classify_by_delay(future_days)
        future_provision_rate = self._calculate_provision_rate(future_classification)

        # Calculate recovery rate
        recovery_rate = self._calculate_recovery_rate(
            classification=future_classification,
            collateral=collateral_type if collateral_type else 'NONE',
            sector=business_sector,
            debt_ratio=debt_ratio,
            seniority_months=seniority_months,
            monthly_income=monthly_income,
            num_incidents=num_incidents,
            account_balance=account_balance,
            on_time_payment_rate=on_time_payment_rate,
            consecutive_delays=consecutive_delays
        )

        recoverable_amount = remaining_bal * recovery_rate
        provision_amount = remaining_bal * future_provision_rate

        # Determine strategy
        strategy_info = self._determine_strategy(
            current_classification,
            future_classification,
            current_delay_days
        )

        # Build result
        result = {
            # Current state
            'current_delay_days': int(current_delay_days),
            'current_classification': current_classification,
            'remaining_balance_fcfa': int(remaining_bal),
            'business_sector': business_sector if business_sector else 'UNKNOWN',
            'collateral_type': collateral_type if collateral_type else 'UNKNOWN',

            # Predictions
            'deterioration_probability': float(round(deterioration_prob, 2)),
            'ml_risk': 'High' if deterioration_prob >= 0.6 else 'Medium' if deterioration_prob >= 0.3 else 'Low',
            'estimated_delay_days_30d': int(future_days),
            'future_classification_30d': future_classification,

            # Financials
            'estimated_recoverable_amount': int(recoverable_amount),
            'recovery_rate': float(round(recovery_rate, 4)),
            'provision_to_set': int(provision_amount),
            'provision_rate': float(future_provision_rate),

            # Actions
            'strategy': strategy_info['strategy'],
            'immediate_action': strategy_info['action'],
            'urgency': strategy_info['urgency'],
            'channel': strategy_info['channel']
        }

        return result

# TRAINING AND TESTING

if __name__ == "__main__":


    df = pd.read_csv('data/dataset_bank_recovery.csv')

    X = df.drop('PAYMENT_DEFAULT', axis=1)
    y = df['PAYMENT_DEFAULT']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\nTrain set: {len(X_train)} | Test set: {len(X_test)}")

    model = BankRecoveryModel()
    model.categorical_features = ['collateral_type', 'business_sector']

    # ── Baseline comparison (sanity check before training the final model) ──
    model.compare_baselines(X_train, y_train, X_test, y_test)

    model.train(X_train, y_train, X_test, y_test, skip_gridsearch=True)

    # prediction test on a few clients
    print("PREDICTION TEST EXAMPLES")

    test_indices = [0, 50, 100, 150, 200]

    for idx in test_indices:
        client = X_test.iloc[[idx]]
        client_id = client['client_id'].iloc[0]

        print(f"\n   CLIENT: {client_id}")

        prediction = model.predict_recovery(client)

        # Results
        print(f"\n CURRENT STATE")
        print(f"   Days overdue: {prediction['current_delay_days']} days")
        print(f"   Classification: {prediction['current_classification']}")
        print(f"   Remaining balance: {prediction['remaining_balance_fcfa']:,} FCFA")
        print(f"   Business sector: {prediction['business_sector']}")
        print(f"   Collateral type: {prediction['collateral_type']}")


        print(f"\n PREDICTIONS (30 days)")
        print(f"   Deterioration probability: {prediction['deterioration_probability']*100:.2f}%")
        print(f"   ML Risk: {prediction['ml_risk']}")
        print(f"   Estimated delay: {prediction['estimated_delay_days_30d']} days")
        print(f"   Future classification: {prediction['future_classification_30d']}")

        print(f"\n FINANCIAL ANALYSIS")
        print(f"   Recoverable amount: {prediction['estimated_recoverable_amount']:,} FCFA")
        print(f"   Recovery rate: {prediction['recovery_rate']*100:.1f}%")
        print(f"   Provision to set: {prediction['provision_to_set']:,} FCFA")
        print(f"   Provision rate: {prediction['provision_rate']*100:.0f}%")

        print(f"\n RECOVERY STRATEGY")
        print(f"   Strategy: {prediction['strategy']}")
        print(f"   Action: {prediction['immediate_action']}")
        print(f"   Urgency: {prediction['urgency']}")
        print(f"   Channel: {prediction['channel']}")



    # ── Visualizations ────────────────────────────────────────────────────
    from sklearn.metrics import precision_recall_curve, roc_curve

    y_pred  = model.y_pred
    y_proba = model.y_proba

    cm = confusion_matrix(y_test, y_pred)

    auc    = roc_auc_score(y_test, y_proba)
    recall = recall_score(y_test, y_pred)
    prec   = precision_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred)

    # ── Extract feature names & XGBoost objects (reused later by SHAP) ────
    xgb_clf   = model.pipeline.named_steps['classifier']
    booster   = xgb_clf.get_booster()
    preprocessor = model.pipeline.named_steps['preprocessor']

    num_features_transformed  = model.numerical_features
    onehot_encoder            = preprocessor.named_transformers_['cat']
    cat_features_transformed  = list(onehot_encoder.get_feature_names_out(model.categorical_features))
    all_feature_names         = num_features_transformed + cat_features_transformed
    booster.feature_names     = all_feature_names

    # End of Selection

    fig = plt.figure(figsize=(22, 20))
    gs  = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35,
                           height_ratios=[1.2, 2.2, 1.0])

    # ── 1. ROC Curve ───────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax1.plot(fpr, tpr, color='#3b82f6', linewidth=2.5, label=f'AUC = {auc:.3f}')
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.4)
    ax1.fill_between(fpr, tpr, alpha=0.08, color='#3b82f6')
    ax1.set_xlabel('False Positive Rate', fontsize=11)
    ax1.set_ylabel('True Positive Rate', fontsize=11)
    ax1.set_title('ROC Curve', fontsize=13, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=11)
    ax1.grid(True, alpha=0.25)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1.02])

    # ── 2. Precision-Recall Curve ──────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    ax2.plot(recall_curve, precision_curve, color='#8b5cf6', linewidth=2.5)
    ax2.fill_between(recall_curve, precision_curve, alpha=0.08, color='#8b5cf6')
    ax2.axvline(recall, color='#ef4444', linestyle='--', linewidth=1.5,
                label=f'Operating point (recall={recall:.0%})')
    ax2.set_xlabel('Recall', fontsize=11)
    ax2.set_ylabel('Precision', fontsize=11)
    ax2.set_title('Precision-Recall Curve', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.25)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1.02])

    # ── 3. Confusion Matrix ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
        xticklabels=['Performing', 'Default'],
        yticklabels=['Performing', 'Default'],
        annot_kws={'size': 16, 'weight': 'bold'},
        linewidths=0.5, linecolor='white'
    )
    ax3.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    ax3.set_ylabel('True Label', fontsize=11)
    ax3.set_xlabel('Predicted Label', fontsize=11)

    # ── 4. Feature Importance (XGBoost gain) ──────────────────────────────
    ax4 = fig.add_subplot(gs[1, :2])
    importance = booster.get_score(importance_type='gain')
    importance_df = (
        pd.DataFrame({'Feature': list(importance.keys()),
                      'Importance': list(importance.values())})
        .sort_values('Importance', ascending=True)
        .tail(15)
    )
    colors = plt.cm.Blues(
        np.linspace(0.35, 0.85, len(importance_df))
    )
    bars = ax4.barh(importance_df['Feature'], importance_df['Importance'],
                    color=colors, edgecolor='white', linewidth=0.5)
    ax4.bar_label(bars, fmt='%.0f', padding=4, fontsize=9)
    ax4.set_title('Top 15 Important Features (XGBoost — gain)',
                  fontsize=13, fontweight='bold')
    ax4.set_xlabel('Gain', fontsize=11)
    ax4.tick_params(axis='y', labelsize=10)
    ax4.tick_params(axis='x', labelsize=9)
    ax4.grid(axis='x', alpha=0.25)
    ax4.spines[['top', 'right']].set_visible(False)

    # ── 5. Probability Distribution ───────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.hist(y_proba[y_test == 0], bins=35, alpha=0.65,
             label='Performing', color='#10b981', edgecolor='white')
    ax5.hist(y_proba[y_test == 1], bins=35, alpha=0.65,
             label='Default', color='#ef4444', edgecolor='white')
    ax5.axvline(0.60, color='#1e293b', linestyle='--', linewidth=1.8,
                label='Decision threshold (0.60)')
    ax5.set_xlabel('Predicted Probability', fontsize=11)
    ax5.set_ylabel('Count', fontsize=11)
    ax5.set_title('Score Distribution by Class', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.25)
    ax5.spines[['top', 'right']].set_visible(False)

    # ── 6. Metrics Summary ─────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, :])
    ax6.axis('off')

    col_labels = ['Metric', 'Value', '', 'Confusion Matrix', '', 'Financial Impact']
    summary_data = [
        ['Recall',    f'{recall:.1%}', '',
         f'True Positives (detected defaults)',  '', f'{cm[1,1]}'],
        ['Precision', f'{prec:.1%}',   '',
         f'False Negatives (missed defaults)',   '', f'{cm[1,0]}'],
        ['F1-Score',  f'{f1:.1%}',     '',
         f'False Positives (false alarms)',       '', f'{cm[0,1]}'],
        ['AUC-ROC',   f'{auc:.3f}',   '',
         f'Detection rate',                       '', f'{cm[1,1]/(cm[1,0]+cm[1,1]):.1%}'],
    ]

    col_w = [0.10, 0.08, 0.04, 0.38, 0.04, 0.18]
    col_x = [sum(col_w[:i]) + 0.04 for i in range(len(col_w))]
    headers = ['Metric', 'Value', '', 'Confusion Matrix Detail', '', 'Count']
    row_colors = ['#f0f4ff', '#ffffff', '#f0f4ff', '#ffffff']

    for ci, (header, x) in enumerate(zip(headers, col_x)):
        if header:
            ax6.text(x, 0.92, header, transform=ax6.transAxes,
                     fontsize=11, fontweight='bold', color='#1e3a8a')

    ax6.plot([0.03, 0.97], [0.88, 0.88], color='#cbd5e1',
             linewidth=1, transform=ax6.transAxes)

    for ri, row in enumerate(summary_data):
        y = 0.72 - ri * 0.18
        bg_color = row_colors[ri]
        ax6.add_patch(plt.Rectangle((0.03, y - 0.06), 0.94, 0.16,
                                     transform=ax6.transAxes,
                                     color=bg_color, zorder=0))
        for ci, (val, x) in enumerate(zip(row, col_x)):
            if val == '':
                continue
            weight = 'bold' if ci == 1 else 'normal'
            color  = '#059669' if (ci == 1 and ri == 0) else \
                     '#dc2626' if (ci == 1 and ri == 1) else '#1e293b'
            ax6.text(x, y + 0.02, val, transform=ax6.transAxes,
                     fontsize=11, fontweight=weight, color=color,
                     verticalalignment='center')

    ax6.set_title('Summary Results', fontsize=13, fontweight='bold',
                  pad=12, loc='left')

    plt.suptitle('XGBoost Bank Recovery Model — Complete Evaluation',
                 fontsize=17, fontweight='bold', y=1.01, color='#1e3a8a')
    plt.tight_layout()
    plt.show()

    # ── SHAP Analysis ──────────────────────────────────────────────────────
    X_test_transformed = preprocessor.transform(X_test)
    explainer  = shap.TreeExplainer(xgb_clf)
    shap_values = explainer.shap_values(X_test_transformed)

    # Beeswarm — direction & magnitude per sample
    plt.figure(figsize=(11, 8))
    shap.summary_plot(shap_values, X_test_transformed,
                      feature_names=all_feature_names, show=False)
    plt.title('SHAP Summary — Feature Impact on Default Prediction',
              fontsize=14, fontweight='bold', pad=14)
    plt.tight_layout()
    plt.show()

    # Bar — mean absolute SHAP value ranking
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_transformed,
                      feature_names=all_feature_names,
                      plot_type='bar', show=False)
    plt.title('SHAP Feature Importance (Mean |SHAP value|)',
              fontsize=14, fontweight='bold', pad=14)
    plt.tight_layout()
    plt.show()

    # ── Save model ─────────────────────────────────────────────────────────
    joblib.dump({
        "pipeline": model.pipeline,
        "feature_names": model.feature_names,
        "categorical_features": model.categorical_features,
        "numerical_features": model.numerical_features
    }, "recovery_model.pkl")
    print("\nModel saved to recovery_model.pkl")
