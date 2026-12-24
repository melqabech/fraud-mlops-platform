-- Test anti-fuite : le jour de sa première apparition, un destinataire n'a aucun historique.
with first_day as (
    select name_dest, min(day) as d from {{ ref('dest_daily_activity') }} group by name_dest
)
select f.tx_id
from {{ ref('fct_scoring_features') }} f
join {{ ref('stg_transactions') }} t using (tx_id)
join first_day fd on fd.name_dest = t.name_dest and fd.d = f.day
where f.dest_n_tx_prev <> 0
