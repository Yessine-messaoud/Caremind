-- FICTIONAL service providers for the CareMind demo.
-- Names, prices and lead times are invented. Any resemblance to real businesses is coincidental.

TRUNCATE providers RESTART IDENTITY;

INSERT INTO providers (name, service_type, city, price_min_eur, price_max_eur, lead_time_days, materials) VALUES
-- Paris
('Pressing Fictif Lumière',        'dry_cleaning', 'Paris',     8.00,  45.00, 2, '{wool,cashmere,silk,cotton,linen,viscose,polyester}'),
('Atelier Retouche Démo Bastille', 'alterations',  'Paris',    10.00,  80.00, 5, '{cotton,linen,denim,wool,polyester,viscose,elastane}'),
('Cordonnerie Exemple Montmartre', 'cobbler',      'Paris',    15.00, 120.00, 7, '{leather,suede}'),
('Répar''Fiction Outdoor',          'repair',       'Paris',    12.00,  90.00, 10, '{nylon,polyester,elastane}'),
('Maison du Cuir Imaginaire',      'repair',       'Paris',    40.00, 300.00, 14, '{leather,suede}'),
('Stoppage Fictif Rive Gauche',    'repair',       'Paris',    25.00, 150.00, 12, '{wool,merino,cashmere,silk}'),
-- Lyon
('Pressing Test Presqu''île',       'dry_cleaning', 'Lyon',      7.00,  40.00, 2, '{wool,cashmere,silk,cotton,linen,viscose,polyester,leather,suede}'),
('Couture & Retouche Démo Croix-Rousse', 'alterations', 'Lyon', 9.00,  70.00, 4, '{cotton,linen,denim,silk,viscose,wool}'),
('Cordonnier Fictif Part-Dieu',    'cobbler',      'Lyon',     12.00, 100.00, 5, '{leather,suede}'),
('Atelier Remaille Imaginaire',    'repair',       'Lyon',     15.00, 110.00, 10, '{wool,merino,cashmere}'),
-- Marseille
('Pressing Exemple Vieux-Port',    'dry_cleaning', 'Marseille', 7.50,  38.00, 3, '{cotton,linen,silk,wool,polyester,viscose}'),
('Retouche Fictive Canebière',     'alterations',  'Marseille', 8.00,  65.00, 4, '{cotton,linen,denim,polyester,elastane}'),
('Cordonnerie Démo Castellane',    'cobbler',      'Marseille', 12.00,  95.00, 6, '{leather,suede}'),
-- Lille
('Pressing Fictif Grand-Place',    'dry_cleaning', 'Lille',     7.00,  42.00, 2, '{wool,cashmere,silk,cotton,linen,leather}'),
('Atelier Denim Imaginaire',       'repair',       'Lille',    15.00,  60.00, 7, '{denim,cotton}'),
('Cordonnerie Test Wazemmes',      'cobbler',      'Lille',    10.00,  90.00, 5, '{leather,suede}'),
-- Bordeaux
('Pressing Démo Chartrons',        'dry_cleaning', 'Bordeaux',  8.00,  44.00, 2, '{wool,cashmere,silk,cotton,linen,viscose}'),
('Retouche Fictive Saint-Pierre',  'alterations',  'Bordeaux', 10.00,  75.00, 5, '{cotton,linen,denim,wool,silk,viscose}'),
('Cuir & Daim Exemple',            'repair',       'Bordeaux', 30.00, 250.00, 12, '{leather,suede}'),
-- Toulouse
('Pressing Imaginaire Capitole',   'dry_cleaning', 'Toulouse',  7.00,  40.00, 3, '{wool,silk,cotton,linen,polyester,viscose}'),
('Cordonnerie Fictive Carmes',     'cobbler',      'Toulouse', 12.00, 110.00, 6, '{leather,suede}'),
('Répar''Sport Démo',               'repair',       'Toulouse', 10.00,  80.00, 8, '{nylon,polyester,elastane}'),
-- Nantes
('Pressing Test Île de Nantes',    'dry_cleaning', 'Nantes',    7.50,  41.00, 2, '{wool,cashmere,silk,cotton,linen,leather,suede}'),
('Retouche Exemple Bouffay',       'alterations',  'Nantes',    9.00,  70.00, 4, '{cotton,linen,denim,elastane,polyester,wool}'),
('Atelier Jean Fictif',            'repair',       'Nantes',   15.00,  65.00, 6, '{denim,cotton}');
