CREATE TABLE public.訂單 (
	訂單_id serial4 NOT NULL,
	客戶_id int4 NULL,
	服務_id int4 NULL,
	服務日期 date NOT NULL,
	價格 numeric(10, 2) NULL,
	CONSTRAINT 訂單_pkey PRIMARY KEY ("訂單_id"),
	CONSTRAINT 訂單_客戶_id_fkey FOREIGN KEY (客戶_id) REFERENCES public.客戶(customer_id),
	CONSTRAINT 訂單_服務_id_fkey FOREIGN KEY (服務_id) REFERENCES public.服務(service_id)
);
