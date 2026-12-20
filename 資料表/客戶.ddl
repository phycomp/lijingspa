CREATE TABLE public.客戶 (
	customer_id serial4 NOT NULL,
	姓名 varchar(5) NOT NULL,
	手機 varchar(10) NULL,
	生日 date NULL,
	性別 varchar(10) NULL,
	地址 varchar(255) NULL,
	備註 text NULL,
	CONSTRAINT 客戶_pkey PRIMARY KEY (customer_id)
);
