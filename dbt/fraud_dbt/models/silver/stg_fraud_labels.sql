{{ config(
    materialized='incremental',
    unique_key='tx_id',
    incremental_strategy='delete+insert',
    post_hook='analyze {{ this }}',
    indexes=[{'columns': ['tx_id'], 'unique': True}, {'columns': ['tx_day']}]
) }}

-- Étiquettes connues à date : chaque étiquette porte le jour où elle est devenue disponible.
select tx_id, is_fraud, tx_day, available_day
from {{ source('bronze', 'raw_fraud_labels') }}
where {{ day_filter('available_day', 'available_day') }}
