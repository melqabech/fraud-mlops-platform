{{ config(
    materialized='incremental',
    unique_key=['name_dest', 'day'],
    incremental_strategy='delete+insert',
    post_hook='analyze {{ this }}',
    indexes=[{'columns': ['name_dest', 'day'], 'unique': True}]
) }}

-- Activité quotidienne de chaque compte destinataire (tous types de transactions).
select name_dest, day, count(*) as n_tx, sum(amount)::double precision as amount_sum
from {{ ref('stg_transactions') }}
where {{ day_filter('day') }}
group by name_dest, day
