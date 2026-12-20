CREATE TABLE public.服務分類 (
	id serial4 NOT NULL,
	分類名稱 varchar(50) NOT NULL,
	CONSTRAINT 服務分類_pkey PRIMARY KEY (id),
	CONSTRAINT 服務分類_分類名稱_key UNIQUE ("分類名稱")
);
