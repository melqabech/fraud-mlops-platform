{{ config(materialized='view') }}

-- Jeu d'entraînement : variables + étiquettes DÉJÀ disponibles (jointure interne).
select f.*, l.is_fraud, l.available_day
from {{ ref('fct_scoring_features') }} f
join {{ ref('stg_fraud_labels') }} l using (tx_id)
