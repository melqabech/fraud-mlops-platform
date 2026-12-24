{{ config(
    materialized='incremental',
    unique_key='tx_id',
    incremental_strategy='delete+insert',
    post_hook='analyze {{ this }}',
    indexes=[{'columns': ['tx_id'], 'unique': True}, {'columns': ['day']}]
) }}

-- Variables de scoring, une ligne par transaction du périmètre.
-- Règle point-in-time : l'historique du destinataire s'arrête à la fin du jour précédent
-- (J-1), exactement ce que le service en ligne connaît (gold.dest_profile après le lot J-1).
-- => aucune fuite intra-journée et parité offline / online.
with new_tx as (
    select *
    from {{ ref('stg_transactions') }}
    where in_scope and {{ day_filter('day') }}
),

dests as (
    select distinct name_dest from new_tx
),

dest_history as (
    select
        a.name_dest,
        a.day,
        coalesce(sum(a.n_tx) over w, 0)::bigint                     as dest_n_tx_prev,
        coalesce(sum(a.amount_sum) over w, 0)::double precision     as dest_amount_prev,
        count(*) over w                                            as dest_days_active_prev
    from {{ ref('dest_daily_activity') }} a
    join dests d on d.name_dest = a.name_dest
    window w as (partition by a.name_dest order by a.day rows between unbounded preceding and 1 preceding)
)

select
    t.tx_id,
    t.day,
    t.step,
    t.hour_of_day,
    t.type,
    (t.type = 'TRANSFER')::int                    as is_transfer,
    t.amount,
    ln(1 + t.amount)                              as log_amount,
    t.oldbalance_dest,
    (t.oldbalance_dest = 0)::int                  as dest_balance_zero,
    h.dest_n_tx_prev,
    h.dest_amount_prev,
    h.dest_days_active_prev,
    (h.dest_n_tx_prev = 0)::int                   as dest_is_new,
    -- variables « artefact » (soldes d'origine), gardées pour l'ablation du rapport
    t.oldbalance_org,
    (t.oldbalance_org = 0)::int                   as org_balance_zero,
    t.amount / nullif(t.oldbalance_org, 0)        as amount_to_balance,
    t.is_flagged_fraud
from new_tx t
join dest_history h on h.name_dest = t.name_dest and h.day = t.day
