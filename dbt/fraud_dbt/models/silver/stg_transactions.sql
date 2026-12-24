{{ config(
    materialized='incremental',
    unique_key='tx_id',
    incremental_strategy='delete+insert',
    post_hook='analyze {{ this }}',
    indexes=[{'columns': ['tx_id'], 'unique': True}, {'columns': ['day']}, {'columns': ['name_dest']}]
) }}

-- Silver : typage, dérivation du jour et de l'heure, périmètre scoré.
select
    tx_id,
    step,
    ((step - 1) / {{ var('steps_per_day') }}) + 1          as day,
    (step - 1) % {{ var('steps_per_day') }}                as hour_of_day,
    type,
    amount::numeric(18, 2)::double precision               as amount,
    name_orig,
    oldbalance_org,
    newbalance_orig,
    name_dest,
    oldbalance_dest,
    newbalance_dest,
    is_flagged_fraud,
    type in ({% for t in var('scope_types') %}'{{ t }}'{% if not loop.last %}, {% endif %}{% endfor %}) as in_scope,
    batch_day,
    loaded_at
from {{ source('bronze', 'raw_transactions') }}
where {{ day_filter('batch_day', 'batch_day') }}
