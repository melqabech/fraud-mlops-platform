-- Aucun montant ni solde négatif en silver.
select tx_id from {{ ref('stg_transactions') }}
where amount < 0 or oldbalance_org < 0 or oldbalance_dest < 0
