{{ config(materialized='table', indexes=[{'columns': ['name_dest'], 'unique': True}]) }}

-- Profil courant de chaque destinataire, lu par l'API en ligne.
-- Après le lot du jour J, il contient l'historique jusqu'à J inclus : c'est l'historique
-- « J-1 » des transactions du jour J+1, même définition que fct_scoring_features.
select
    name_dest,
    sum(n_tx)::bigint             as dest_n_tx_prev,
    sum(amount_sum)::double precision as dest_amount_prev,
    count(*)         as dest_days_active_prev,
    max(day)         as last_day
from {{ ref('dest_daily_activity') }}
group by name_dest
